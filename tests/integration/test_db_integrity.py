"""M2 exit criterion: immutability triggers are enforced, and trajectory integrity rules hold in the database.

These run as the schema *owner*: the triggers bind every role, not only the restricted ones.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.contracts.enums import RunPurpose
from evoloop.contracts.ids import new_id
from evoloop.db.engine import make_engine
from evoloop.db.sealed_tables import sealed_trajectories
from evoloop.db.settings import DbSettings
from evoloop.db.tables import IMMUTABLE_TABLES
from evoloop.registry.store import PostgresRegistry
from evoloop.trajectory.sinks import SinkError
from evoloop.trajectory.store import TrajectoryStore
from tests import factories
from tests.db_samples import (
    child_bundle,
    populate_memory,
    populate_skills,
    register_basics,
    sample_trajectory,
    tracking_store,
)
from tests.evaluation_support import GOOD, archive_candidate, evaluator
from tests.pg_support import requires_postgres
from tests.policy_support import populate_policy
from tests.study_support import record_experiment

pytestmark = requires_postgres


def run(settings: DbSettings, body: Callable[[AsyncEngine], Awaitable[object]]) -> object:
    async def main() -> object:
        engine = make_engine(settings)
        try:
            return await body(engine)
        finally:
            await engine.dispose()

    return asyncio.run(main())


def sqlstate(exc: BaseException) -> str | None:
    orig = getattr(exc, "orig", None)
    return getattr(orig, "sqlstate", None) or getattr(getattr(orig, "__cause__", None), "sqlstate", None)


async def expect_error(engine: AsyncEngine, sql: str, state: str, match: str = "") -> None:
    with pytest.raises(DBAPIError) as info:
        async with engine.begin() as conn:
            await conn.execute(text(sql))
    assert sqlstate(info.value) == state, f"{sql}: {info.value}"
    assert match in str(info.value)


async def populate(engine: AsyncEngine) -> tuple[str, str]:
    """At least one row in every immutable table. Returns (core trajectory id, sealed trajectory id)."""
    await register_basics(engine)
    registry = PostgresRegistry(engine)
    child = child_bundle()
    await registry.register(child, factories.v0_bundle().content_hash(), origin="evolution", generation=1)
    agent = await registry.ensure_agent("integrity-agent")
    await registry.initialize("exp-1", agent, factories.v0_bundle().content_hash(), "start")  # writes audit.audit_log
    # one evaluated candidate fills the sealed evaluation tables and core.promotions
    candidate = await archive_candidate(engine, GOOD)
    await evaluator(engine, agent, experiment_id="exp-1").evaluate(candidate.candidate_id)
    await populate_policy(engine, agent)
    artifacts = tracking_store()
    core = sample_trajectory(artifacts)
    await TrajectoryStore(engine).save(core, artifacts.records.values())
    await populate_memory(engine, [core])
    await populate_skills(engine, core.trajectory_id)
    sealed = sample_trajectory(artifacts, purpose=RunPurpose.TEST_EVAL)
    await TrajectoryStore(engine, sealed_trajectories).save(sealed, artifacts.records.values())
    await record_experiment(engine)
    return core.trajectory_id, sealed.trajectory_id


def test_immutable_tables_reject_update_delete_truncate(pg_db: DbSettings) -> None:
    async def body(engine: AsyncEngine) -> None:
        await populate(engine)
        for table in IMMUTABLE_TABLES:
            async with engine.connect() as conn:
                count = (await conn.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one()
                column = (
                    await conn.execute(
                        text(
                            "SELECT column_name FROM information_schema.columns"
                            " WHERE table_schema = :s AND table_name = :t AND is_identity = 'NO'"
                            " ORDER BY ordinal_position LIMIT 1"
                        ),
                        {"s": table.split(".")[0], "t": table.split(".")[1]},
                    )
                ).scalar_one()
            assert count > 0, f"{table} has no rows to attack"
            await expect_error(engine, f"UPDATE {table} SET {column} = {column}", "EV001", "immutable")
            await expect_error(engine, f"DELETE FROM {table}", "EV001", "immutable")
            await expect_error(engine, f"TRUNCATE {table} CASCADE", "EV001", "immutable")
            async with engine.connect() as conn:
                assert (await conn.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one() == count

    run(pg_db, body)


def test_finalized_trajectories_are_immutable(pg_db: DbSettings) -> None:
    async def body(engine: AsyncEngine) -> None:
        core_id, sealed_id = await populate(engine)
        for schema, tid in (("core", core_id), ("sealed", sealed_id)):
            t = f"{schema}.trajectories"
            await expect_error(engine, f"UPDATE {t} SET cost_usd = 0 WHERE id = '{tid}'", "EV001", "finalized")
            await expect_error(engine, f"UPDATE {t} SET finalized = false WHERE id = '{tid}'", "EV001", "finalized")
            await expect_error(engine, f"DELETE FROM {t} WHERE id = '{tid}'", "EV001", "cannot be deleted")
            await expect_error(engine, f"TRUNCATE {t} CASCADE", "EV001", "immutable")
            await expect_error(
                engine,
                f"INSERT INTO {schema}.trajectory_events (trajectory_id, seq, type, ts, payload)"
                f" VALUES ('{tid}', 15, 'task_completed', now(), '{{}}')",
                "EV001",
                "finalized",
            )

    run(pg_db, body)


def test_unfinalized_trajectory_rules(pg_db: DbSettings) -> None:
    """While a run is in progress only its end-of-run columns may change, events must be contiguous and refer to
    registered artifacts, and finalising requires a closing task_completed event."""

    async def body(engine: AsyncEngine) -> None:
        await register_basics(engine)
        artifacts = tracking_store()
        traj = sample_trajectory(artifacts)
        store = TrajectoryStore(engine)
        sink = store.sink(_header(traj), artifacts)
        for event in traj.events[:3]:
            await sink.emit(event)
        tid = traj.trajectory_id
        t = "core.trajectories"
        await expect_error(engine, f"UPDATE {t} SET task_id = 'other' WHERE id = '{tid}'", "EV001", "end-of-run")
        await expect_error(engine, f"UPDATE {t} SET seed = 99 WHERE id = '{tid}'", "EV001", "end-of-run")
        await expect_error(engine, f"DELETE FROM {t} WHERE id = '{tid}'", "EV001", "cannot be deleted")
        async with engine.begin() as conn:  # end-of-run columns may change before finalisation
            await conn.execute(text(f"UPDATE {t} SET cost_usd = 0.5 WHERE id = '{tid}'"))
        await expect_error(
            engine,
            f"UPDATE {t} SET finalized = true, outcome = 'finished', ended_at = now() WHERE id = '{tid}'",
            "EV002",
            "task_completed",
        )
        insert = (
            "INSERT INTO core.trajectory_events (trajectory_id, seq, type, ts, payload, artifact_refs)"
            f" VALUES ('{tid}', {{seq}}, 'tool_response', now(), '{{{{}}}}', {{refs}})"
        )
        await expect_error(engine, insert.format(seq=7, refs="'{}'"), "EV002", "not contiguous")
        missing = "sha256:" + "0" * 64
        await expect_error(engine, insert.format(seq=3, refs=f"ARRAY['{missing}']"), "EV002", "unregistered")
        await expect_error(
            engine,
            "INSERT INTO core.trajectories (id, schema_version, task_id, agent_version_hash, purpose, seed,"
            " repeat_idx, repository, limits, started_at, ended_at, outcome, finalized) SELECT"
            f" '{new_id()}', schema_version, task_id, agent_version_hash, purpose, seed, repeat_idx, repository,"
            f" limits, started_at, now(), 'finished', true FROM {t} WHERE id = '{tid}'",
            "EV002",
            "inserted unfinalized",
        )
        # The sink keeps going after the rejected writes, and the trajectory finalises normally.
        for event in traj.events[3:]:
            await sink.emit(event)
        await sink.finalize(traj.outcome)  # type: ignore[arg-type]
        await store.finalize(traj, artifacts.records.values())
        assert await store.get(tid) == traj

    run(pg_db, body)


def test_purpose_must_match_schema(pg_db: DbSettings) -> None:
    async def body(engine: AsyncEngine) -> None:
        await register_basics(engine)
        artifacts = tracking_store()
        with pytest.raises(SinkError, match="does not belong"):
            await TrajectoryStore(engine).save(sample_trajectory(artifacts, purpose=RunPurpose.TEST_EVAL))
        with pytest.raises(SinkError, match="does not belong"):
            await TrajectoryStore(engine, sealed_trajectories).save(sample_trajectory(artifacts))
        # The database enforces it too, independently of the store.
        traj = sample_trajectory(artifacts)
        await TrajectoryStore(engine).save(traj, artifacts.records.values())
        await expect_error(
            engine,
            "INSERT INTO core.trajectories (id, schema_version, task_id, agent_version_hash, purpose, seed,"
            f" repeat_idx, repository, limits, started_at) SELECT '{new_id()}', schema_version, task_id,"
            " agent_version_hash, 'test_eval', seed, repeat_idx, repository, limits, started_at"
            f" FROM core.trajectories WHERE id = '{traj.trajectory_id}'",
            "23514",
            "ck_core_trajectories_purpose",
        )

    run(pg_db, body)


def _header(traj: object) -> object:
    from evoloop.trajectory.store import _header_of

    return _header_of(traj)  # type: ignore[arg-type]
