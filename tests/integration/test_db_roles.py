"""Access separation (data-model.md section 1, ADR-004): the learner role cannot touch ``sealed`` at all and can only
insert into ``audit``; the eval role reads ``core`` and writes ``sealed``.

Tests connect as the owner and ``SET ROLE`` to the restricted role, which applies exactly that role's privileges.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.contracts.enums import RunPurpose
from evoloop.db.engine import make_engine
from evoloop.db.sealed_tables import sealed_trajectories
from evoloop.db.settings import EVAL_ROLE, LEARNER_ROLE, DbSettings
from evoloop.registry.store import PostgresRegistry
from evoloop.trajectory.store import TrajectoryQuery, TrajectoryStore
from tests import factories
from tests.db_samples import register_basics, sample_trajectory, tracking_store
from tests.pg_support import requires_postgres

pytestmark = requires_postgres
DENIED = "42501"  # insufficient_privilege


def run(settings: DbSettings, body: Callable[[AsyncEngine, AsyncEngine, AsyncEngine], Awaitable[None]]) -> None:
    async def main() -> None:
        owner = make_engine(settings)
        learner = make_engine(settings, assume_role=LEARNER_ROLE)
        evaluator = make_engine(settings, assume_role=EVAL_ROLE)
        try:
            await body(owner, learner, evaluator)
        finally:
            for engine in (owner, learner, evaluator):
                await engine.dispose()

    asyncio.run(main())


async def denied(engine: AsyncEngine, sql: str) -> None:
    with pytest.raises(DBAPIError) as info:
        async with engine.begin() as conn:
            await conn.execute(text(sql))
    assert getattr(info.value.orig, "sqlstate", None) == DENIED, f"{sql}: {info.value}"


async def tables(owner: AsyncEngine, schema: str) -> list[str]:
    async with owner.connect() as conn:
        rows = await conn.execute(
            text("SELECT table_name FROM information_schema.tables WHERE table_schema = :s ORDER BY 1"), {"s": schema}
        )
        return [f"{schema}.{name}" for (name,) in rows.all()]


def test_assumed_role_survives_rollbacks(pg_db: DbSettings) -> None:
    """Guards the test harness itself: a role assumed via SET ROLE would be undone by the first failed statement,
    and every later privilege check would silently run as the owner."""

    async def body(_owner: AsyncEngine, learner: AsyncEngine, _eval: AsyncEngine) -> None:
        for _ in range(3):
            await denied(learner, "SELECT * FROM sealed.trajectories")
            async with learner.connect() as conn:
                assert (await conn.execute(text("SELECT current_user"))).scalar_one() == LEARNER_ROLE

    run(pg_db, body)


def test_learner_is_denied_on_every_sealed_table(pg_db: DbSettings) -> None:
    async def body(owner: AsyncEngine, learner: AsyncEngine, _eval: AsyncEngine) -> None:
        sealed = await tables(owner, "sealed")
        assert len(sealed) == 11  # trajectories (4 tables), evaluation records (4, M6) and experiments (3, M8)
        for table in sealed:
            await denied(learner, f"SELECT * FROM {table} LIMIT 1")
            await denied(learner, f"SELECT count(*) FROM {table}")
            await denied(learner, f"INSERT INTO {table} DEFAULT VALUES")
            await denied(learner, f"DELETE FROM {table}")
            async with owner.connect() as conn:  # not only closed by the schema: no privilege on the table either
                held = "SELECT has_table_privilege(:r, :t, 'SELECT, INSERT, UPDATE, DELETE, TRUNCATE')"
                assert (await conn.execute(text(held), {"r": LEARNER_ROLE, "t": table})).scalar_one() is False
        await denied(learner, "CREATE TABLE sealed.planted (x int)")
        # Not even through the store: the learner cannot read sealed trajectories.
        with pytest.raises(DBAPIError):
            await TrajectoryStore(learner, sealed_trajectories).list(
                TrajectoryQuery(purposes=frozenset({RunPurpose.TEST_EVAL}))
            )

    run(pg_db, body)


def test_audit_is_insert_only_for_both_roles(pg_db: DbSettings) -> None:
    async def body(_owner: AsyncEngine, learner: AsyncEngine, evaluator: AsyncEngine) -> None:
        for engine in (learner, evaluator):
            async with engine.begin() as conn:
                await conn.execute(
                    text("INSERT INTO audit.audit_log (action, entity_type, entity_id) VALUES ('t', 'test', 'x')")
                )
            await denied(engine, "SELECT * FROM audit.audit_log")
            await denied(engine, "UPDATE audit.audit_log SET action = 'x'")

    run(pg_db, body)


def test_learner_writes_core_and_eval_writes_sealed(pg_db: DbSettings) -> None:
    async def body(owner: AsyncEngine, learner: AsyncEngine, evaluator: AsyncEngine) -> None:
        await register_basics(learner)  # the learner can register versions and model configs
        artifacts = tracking_store()
        pilot = sample_trajectory(artifacts, purpose=RunPurpose.PILOT)
        await TrajectoryStore(learner).save(pilot, artifacts.records.values())
        assert await TrajectoryStore(learner).get(pilot.trajectory_id) == pilot

        test_run = sample_trajectory(artifacts, purpose=RunPurpose.TEST_EVAL)
        await TrajectoryStore(evaluator, sealed_trajectories).save(test_run, artifacts.records.values())
        assert await TrajectoryStore(evaluator, sealed_trajectories).get(test_run.trajectory_id) == test_run
        assert await TrajectoryStore(evaluator).get(pilot.trajectory_id) == pilot  # eval reads core

        # The eval role cannot write learning-plane data.
        with pytest.raises(DBAPIError):
            await TrajectoryStore(evaluator).save(sample_trajectory(artifacts), artifacts.records.values())
        await denied(evaluator, "UPDATE core.agents SET description = 'x'")
        with pytest.raises(DBAPIError):
            await PostgresRegistry(evaluator).register(factories.v0_bundle().model_copy())
        await denied(evaluator, f"DELETE FROM core.trajectories WHERE id = '{pilot.trajectory_id}'")

    run(pg_db, body)
