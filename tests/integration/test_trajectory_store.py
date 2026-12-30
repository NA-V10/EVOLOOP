"""Trajectory store and registry against Postgres: exact round-trips, streaming writes, retrieval, lineage."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.contracts.enums import PromotionKind, RunOutcome, RunPurpose
from evoloop.contracts.protocols import AgentRegistry
from evoloop.db.engine import make_engine
from evoloop.db.settings import DbSettings
from evoloop.registry.store import PostgresRegistry, RegistryError
from evoloop.trajectory.sinks import SinkError
from evoloop.trajectory.store import TrajectoryNotFoundError, TrajectoryQuery, TrajectoryStore, _header_of
from tests import factories
from tests.db_samples import child_bundle, register_basics, sample_trajectory, tracking_store
from tests.pg_support import requires_postgres

pytestmark = requires_postgres


def run(settings: DbSettings, body: Callable[[AsyncEngine], Awaitable[None]]) -> None:
    async def main() -> None:
        engine = make_engine(settings)
        try:
            await register_basics(engine)
            await body(engine)
        finally:
            await engine.dispose()

    asyncio.run(main())


def test_save_and_get_round_trip_exactly(pg_db: DbSettings) -> None:
    """A stored trajectory comes back as an identical contract: every header field and every event."""

    async def body(engine: AsyncEngine) -> None:
        artifacts = tracking_store()
        traj = sample_trajectory(artifacts).model_copy(update={"recording_ref": None})
        store = TrajectoryStore(engine)
        await store.save(traj, artifacts.records.values())
        back = await store.get(traj.trajectory_id)
        assert back == traj
        assert back.model_dump(mode="json") == traj.model_dump(mode="json")
        assert {e.type for e in back.events} == {e.type for e in factories.trajectory().events}
        assert await store.is_finalized(traj.trajectory_id)
        tool_events = await store.events(traj.trajectory_id, types=["tool_invoked", "tool_response"])
        assert [e.type for e in tool_events] == ["tool_invoked", "tool_response"]
        with pytest.raises(TrajectoryNotFoundError):
            await store.get(sample_trajectory(artifacts).trajectory_id)

    run(pg_db, body)


def test_streaming_sink_writes_as_it_goes_and_finalize_checks_events(pg_db: DbSettings) -> None:
    async def body(engine: AsyncEngine) -> None:
        artifacts = tracking_store()
        traj = sample_trajectory(artifacts)
        store = TrajectoryStore(engine)
        sink = store.sink(_header_of(traj), artifacts)
        for event in traj.events[:5]:
            await sink.emit(event)
        # Mid-run: visible as unfinalized, hidden from the default (finalized-only) listing.
        assert not await store.is_finalized(traj.trajectory_id)
        partial = await store.get(traj.trajectory_id)
        assert partial.outcome is None and len(partial.events) == 5
        q = TrajectoryQuery(purposes=frozenset({RunPurpose.TRAIN}))
        assert (await store.list(q)).rows == ()
        assert len((await store.list(TrajectoryQuery(purposes=q.purposes, finalized_only=False))).rows) == 1

        with pytest.raises(SinkError, match="expected seq 5"):
            await sink.emit(traj.events[6])
        for event in traj.events[5:]:
            await sink.emit(event)
        await sink.finalize(RunOutcome.FINISHED)
        with pytest.raises(SinkError, match="already finalised"):
            await sink.emit(traj.events[0])

        tampered = traj.model_copy(
            update={"events": (*traj.events[:-1], traj.events[-1].model_copy(update={"summary": "x"}))}
        )
        with pytest.raises(SinkError, match="differ"):
            await store.finalize(tampered, artifacts.records.values())
        await store.finalize(traj, artifacts.records.values())
        assert await store.get(traj.trajectory_id) == traj

    run(pg_db, body)


def test_sink_refuses_artifacts_the_run_never_stored(pg_db: DbSettings) -> None:
    async def body(engine: AsyncEngine) -> None:
        artifacts = tracking_store()
        traj = sample_trajectory(artifacts)
        sink = TrajectoryStore(engine).sink(_header_of(traj), tracking_store())
        for event in traj.events[:5]:
            await sink.emit(event)
        with pytest.raises(SinkError, match="never stored"):
            await sink.emit(traj.events[5])  # tool_response with an output_ref from another store

    run(pg_db, body)


def test_listing_filters_and_pages(pg_db: DbSettings) -> None:
    async def body(engine: AsyncEngine) -> None:
        artifacts = tracking_store()
        store = TrajectoryStore(engine)
        saved = []
        for i in range(7):
            purpose = RunPurpose.PILOT if i % 3 == 0 else RunPurpose.TRAIN
            t = sample_trajectory(artifacts, purpose=purpose, task_id=f"task-{i % 2}", experiment_id="exp-a")
            await store.save(t, artifacts.records.values())
            saved.append(t)
        with pytest.raises(ValueError, match="at least one purpose"):
            await store.list(TrajectoryQuery(purposes=frozenset()))

        train = [t.trajectory_id for t in saved if t.purpose is RunPurpose.TRAIN]
        seen: list[str] = []
        cursor = None
        while True:
            page = await store.list(TrajectoryQuery(purposes=frozenset({RunPurpose.TRAIN}), after=cursor, limit=2))
            seen += [r.trajectory_id for r in page.rows]
            if page.next_cursor is None:
                break
            cursor = page.next_cursor
        assert seen == train, "train runs only, in creation order, each exactly once"

        q = TrajectoryQuery(purposes=frozenset({RunPurpose.TRAIN, RunPurpose.PILOT}), task_id="task-0")
        assert {r.task_id for r in (await store.list(q)).rows} == {"task-0"}
        row = (await store.list(q)).rows[0]
        assert row.outcome is RunOutcome.FINISHED and row.finalized and row.usage.prompt_tokens == 1200
        none = TrajectoryQuery(purposes=frozenset({RunPurpose.TRAIN}), outcomes=frozenset({RunOutcome.ENV_ERROR}))
        assert (await store.list(none)).rows == ()

    run(pg_db, body)


def test_registry_versions_lineage_pointers_and_rollback(pg_db: DbSettings) -> None:
    async def body(engine: AsyncEngine) -> None:
        reg = PostgresRegistry(engine)
        assert isinstance(reg, AgentRegistry)
        v0 = factories.v0_bundle()
        root = await reg.register(v0, origin="seed")
        assert root == v0.content_hash() and await reg.register(v0, origin="seed") == root  # idempotent
        assert await reg.get(root) == v0 and await reg.parent_of(root) is None
        child = await reg.register(child_bundle(), root, origin="evolution", generation=1)
        assert await reg.parent_of(child) == root
        with pytest.raises(RegistryError, match="own parent"):
            await reg.register(child_bundle(), child)
        with pytest.raises(RegistryError, match="not registered"):
            await reg.get("sha256:" + "1" * 64)

        config = factories.coder_model()
        assert await reg.model_config(await reg.register_model_config(config)) == config

        agent = await reg.ensure_agent("b4-arm")
        assert await reg.ensure_agent("b4-arm") == agent
        start = await reg.initialize("exp-1", agent, child, "start from the child")
        assert start.kind is PromotionKind.INITIALIZE and await reg.active("exp-1", agent) == child
        with pytest.raises(RegistryError, match="not an ancestor"):
            await reg.rollback("exp-1", agent, "sideways", to_version_hash=child_bundle().content_hash())
        back = await reg.rollback("exp-1", agent, "back to the root")
        assert (back.from_version_hash, back.to_version_hash) == (child, root)
        assert await reg.active("exp-1", agent) == root
        with pytest.raises(RegistryError, match="no parent"):
            await reg.rollback("exp-1", agent, "again")
        assert [p.kind for p in await reg.promotions("exp-1")] == [PromotionKind.INITIALIZE, PromotionKind.ROLLBACK]
        async with engine.connect() as conn:
            actions = (await conn.execute(text("SELECT action FROM audit.audit_log ORDER BY id"))).scalars().all()
        assert actions == [
            "promotion.initialize",
            "active_pointer.insert",
            "promotion.rollback",
            "active_pointer.update",
        ]

    run(pg_db, body)
