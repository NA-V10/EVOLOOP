"""Postgres trajectory persistence and retrieval (architecture.md section 4.3).

Write path, crash-safe:

1. :class:`PostgresEventSink` inserts the trajectory header (unfinalized) with the first event, then every event as
   it is emitted. Artifacts an event refers to are registered first; the database refuses events whose artifacts
   are unknown, events out of sequence, and events for finalized trajectories.
2. After the run, :meth:`TrajectoryStore.finalize` checks that the stored events equal the assembled trajectory's
   events, then writes the end-of-run columns and sets ``finalized``. From then on the row and its events are
   immutable (DB triggers). A run that dies midway stays visible as an unfinalized trajectory; nothing is lost.

Read path: :meth:`TrajectoryStore.get` rebuilds the exact :class:`Trajectory` contract; :meth:`TrajectoryStore.list`
pages through headers. Listing requires explicit purposes, so learning code cannot pick up pilot runs by accident
(ADR-017).

The store is schema-agnostic: it is given the core tables by default. Sealed tables come from
``evoloop.db.sealed_tables``, which only the evaluation plane may import.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from evoloop.contracts.enums import RunOutcome, RunPurpose, Workload
from evoloop.contracts.events import TRAJECTORY_EVENT_ADAPTER, TrajectoryEvent
from evoloop.contracts.model import Usage
from evoloop.contracts.protocols import ArtifactStore
from evoloop.contracts.task import ExecutionLimits, RepositoryRef
from evoloop.contracts.tools import TestSummary
from evoloop.contracts.trajectory import Trajectory
from evoloop.db.engine import transaction
from evoloop.db.tables import TrajectoryTables, core_trajectories
from evoloop.trajectory.artifacts import artifact_ref
from evoloop.trajectory.sinks import SinkError, TrajectoryHeader

MAX_PAGE = 500


class TrajectoryNotFoundError(LookupError):
    pass


def storage_uri(ref: str) -> str:
    """Location of a blob relative to the artifact root (the ``LocalArtifactStore`` layout)."""
    hexd = ref.removeprefix("sha256:")
    return f"sha256/{hexd[:2]}/{hexd[2:4]}/{hexd}"


def event_artifact_refs(event: TrajectoryEvent) -> tuple[str, ...]:
    """Every artifact an event points to (fields named ``*_ref``)."""
    refs = []
    for name in type(event).model_fields:
        if name.endswith("_ref"):
            value = getattr(event, name)
            if value is not None:
                refs.append(str(value))
    return tuple(refs)


@dataclass(frozen=True)
class ArtifactRecord:
    ref: str
    size: int
    media_type: str


class TrackingArtifactStore:
    """Wraps an artifact store and remembers size and media type of every blob put, so they can be registered."""

    def __init__(self, inner: ArtifactStore) -> None:
        self.inner = inner
        self.records: dict[str, ArtifactRecord] = {}

    def put(self, data: bytes, media_type: str = "application/octet-stream") -> str:
        ref = self.inner.put(data, media_type)
        if ref != artifact_ref(data):
            raise SinkError(f"artifact store returned {ref} for content hashing to {artifact_ref(data)}")
        self.records.setdefault(ref, ArtifactRecord(ref, len(data), media_type))
        return ref

    def get(self, ref: str) -> bytes:
        return self.inner.get(ref)


@dataclass(frozen=True)
class TrajectoryQuery:
    purposes: frozenset[RunPurpose]
    """Required and non-empty: callers say which kinds of run they want (pilot runs are never implied)."""
    task_id: str | None = None
    experiment_id: str | None = None
    agent_version_hash: str | None = None
    outcomes: frozenset[RunOutcome] | None = None
    finalized_only: bool = True
    after: str | None = None
    """Cursor: the last id of the previous page (ids are UUIDv7, so id order is creation order)."""
    limit: int = 50


@dataclass(frozen=True)
class TrajectoryRow:
    """A trajectory header without its events (for listings)."""

    trajectory_id: str
    task_id: str
    purpose: RunPurpose
    agent_version_hash: str
    experiment_id: str | None
    started_at: datetime
    ended_at: datetime | None
    outcome: RunOutcome | None
    finalized: bool
    visible_tests: TestSummary | None
    usage: Usage
    cost_usd: float
    wall_ms: float


@dataclass(frozen=True)
class Page:
    rows: tuple[TrajectoryRow, ...]
    next_cursor: str | None


@dataclass
class _Pending:
    header: TrajectoryHeader
    started_at: datetime | None = None
    trajectory_id: str | None = None
    count: int = 0
    closed: bool = False
    registered: set[str] = field(default_factory=set)


class TrajectoryStore:
    def __init__(self, engine: AsyncEngine, tables: TrajectoryTables = core_trajectories) -> None:
        self.engine = engine
        self.t = tables

    # ------------------------------------------------------------ write path

    def sink(self, header: TrajectoryHeader, artifacts: TrackingArtifactStore) -> PostgresEventSink:
        """A streaming sink. The trajectory's ``started_at`` is the timestamp of its first event."""
        if header.purpose not in self.t.purposes:
            raise SinkError(f"purpose {header.purpose} does not belong in schema {self.t.schema}")
        return PostgresEventSink(self, _Pending(header), artifacts)

    async def register_artifacts(self, records: Iterable[ArtifactRecord], conn: AsyncConnection | None = None) -> None:
        rows = [
            {"sha256": r.ref, "size": r.size, "media_type": r.media_type, "storage_uri": storage_uri(r.ref)}
            for r in records
        ]
        if not rows:
            return
        async with transaction(self.engine, conn) as c:
            await c.execute(insert(self.t.artifacts).values(rows).on_conflict_do_nothing(index_elements=["sha256"]))

    async def _insert_header(self, conn: AsyncConnection, trajectory_id: str, p: _Pending) -> None:
        h = p.header
        await conn.execute(
            insert(self.t.trajectories).values(
                id=trajectory_id,
                schema_version="trajectory/1",
                task_id=h.task_id,
                agent_version_hash=h.agent_version_hash,
                learning_policy_id=h.learning_policy_id,
                memory_snapshot_id=h.memory_snapshot_id,
                experiment_id=h.experiment_id,
                purpose=str(h.purpose),
                seed=h.seed,
                repeat_idx=h.repeat_idx,
                repository=h.repository.model_dump(mode="json"),
                limits=h.limits.model_dump(mode="json"),
                started_at=p.started_at,
            )
        )
        await conn.execute(
            insert(self.t.model_configs).values(
                [
                    {"trajectory_id": trajectory_id, "workload": str(w), "model_config_hash": digest}
                    for w, digest in sorted(h.model_config_hashes.items())
                ]
            )
        )

    async def _insert_event(self, conn: AsyncConnection, event: TrajectoryEvent) -> None:
        await conn.execute(
            insert(self.t.events).values(
                trajectory_id=event.trajectory_id,
                seq=event.seq,
                type=event.type,
                ts=event.ts,
                summary=event.summary,
                payload=TRAJECTORY_EVENT_ADAPTER.dump_python(event, mode="json"),
                artifact_refs=list(event_artifact_refs(event)),
            )
        )

    async def finalize(
        self,
        trajectory: Trajectory,
        artifacts: Iterable[ArtifactRecord] = (),
    ) -> None:
        """Seal a trajectory whose header and events were streamed by a sink. Its events must match exactly."""
        async with self.engine.begin() as conn:
            await self.register_artifacts(artifacts, conn)
            stored = await self._events(conn, trajectory.trajectory_id, None)
            if [_dump(e) for e in stored] != [_dump(e) for e in trajectory.events]:
                raise SinkError(f"stored events of {trajectory.trajectory_id} differ from the assembled trajectory")
            await self._finalize_header(conn, trajectory)

    async def save(self, trajectory: Trajectory, artifacts: Iterable[ArtifactRecord] = ()) -> None:
        """Store a complete trajectory in one transaction (imports, tests). Same checks as the streaming path."""
        if trajectory.outcome is None:
            raise SinkError("only finished trajectories can be saved whole")
        if trajectory.purpose not in self.t.purposes:
            raise SinkError(f"purpose {trajectory.purpose} does not belong in schema {self.t.schema}")
        p = _Pending(_header_of(trajectory), started_at=trajectory.started_at)
        async with self.engine.begin() as conn:
            await self.register_artifacts(artifacts, conn)
            await self._insert_header(conn, trajectory.trajectory_id, p)
            for event in trajectory.events:
                await self._insert_event(conn, event)
            await self._finalize_header(conn, trajectory)

    async def _finalize_header(self, conn: AsyncConnection, t: Trajectory) -> None:
        tests = t.visible_tests
        result = await conn.execute(
            sa.update(self.t.trajectories)
            .where(self.t.trajectories.c.id == t.trajectory_id)
            .values(
                sandbox_image_id=t.sandbox_image_id,
                ended_at=t.ended_at,
                outcome=None if t.outcome is None else str(t.outcome),
                visible_passed=None if tests is None else tests.passed,
                visible_failed=None if tests is None else tests.failed,
                visible_errors=None if tests is None else tests.errors,
                visible_skipped=None if tests is None else tests.skipped,
                final_patch_ref=t.final_patch_ref,
                recording_ref=t.recording_ref,
                tokens_prompt=t.usage.prompt_tokens,
                tokens_completion=t.usage.completion_tokens,
                tokens_cached=t.usage.cached_tokens,
                tokens_reasoning=t.usage.reasoning_tokens,
                cost_usd=t.cost_usd,
                wall_ms=t.wall_ms,
                sandbox_ms=t.sandbox_ms,
                finalized=True,
            )
        )
        if result.rowcount != 1:
            raise TrajectoryNotFoundError(t.trajectory_id)
        stored = await self._get(conn, t.trajectory_id)
        if stored != t:
            raise SinkError(f"trajectory {t.trajectory_id} does not round-trip through the store")

    # ------------------------------------------------------------ read path

    async def get(self, trajectory_id: str) -> Trajectory:
        async with self.engine.connect() as conn:
            return await self._get(conn, trajectory_id)

    async def is_finalized(self, trajectory_id: str) -> bool:
        async with self.engine.connect() as conn:
            value = (
                await conn.execute(
                    sa.select(self.t.trajectories.c.finalized).where(self.t.trajectories.c.id == trajectory_id)
                )
            ).scalar_one_or_none()
        if value is None:
            raise TrajectoryNotFoundError(trajectory_id)
        return bool(value)

    async def events(self, trajectory_id: str, types: Sequence[str] | None = None) -> tuple[TrajectoryEvent, ...]:
        async with self.engine.connect() as conn:
            return await self._events(conn, trajectory_id, types)

    async def cost_of(self, experiment_id: str) -> float:
        """Total model cost of the experiment's runs in this schema."""
        t = self.t.trajectories.c
        async with self.engine.connect() as conn:
            total = await conn.execute(sa.select(sa.func.sum(t.cost_usd)).where(t.experiment_id == experiment_id))
            return float(total.scalar_one() or 0.0)

    async def list(self, query: TrajectoryQuery) -> Page:
        if not query.purposes:
            raise ValueError("TrajectoryQuery.purposes must name at least one purpose")
        if not 1 <= query.limit <= MAX_PAGE:
            raise ValueError(f"limit must be between 1 and {MAX_PAGE}")
        c = self.t.trajectories.c
        stmt = sa.select(self.t.trajectories).where(c.purpose.in_([str(p) for p in query.purposes]))
        if query.task_id is not None:
            stmt = stmt.where(c.task_id == query.task_id)
        if query.experiment_id is not None:
            stmt = stmt.where(c.experiment_id == query.experiment_id)
        if query.agent_version_hash is not None:
            stmt = stmt.where(c.agent_version_hash == query.agent_version_hash)
        if query.outcomes is not None:
            stmt = stmt.where(c.outcome.in_([str(o) for o in query.outcomes]))
        if query.finalized_only:
            stmt = stmt.where(c.finalized.is_(True))
        if query.after is not None:
            stmt = stmt.where(c.id > query.after)
        stmt = stmt.order_by(c.id).limit(query.limit + 1)
        async with self.engine.connect() as conn:
            rows = (await conn.execute(stmt)).mappings().all()
        page = [_row(r) for r in rows[: query.limit]]
        more = len(rows) > query.limit
        return Page(tuple(page), page[-1].trajectory_id if more and page else None)

    async def _get(self, conn: AsyncConnection, trajectory_id: str) -> Trajectory:
        row = (
            (await conn.execute(sa.select(self.t.trajectories).where(self.t.trajectories.c.id == trajectory_id)))
            .mappings()
            .first()
        )
        if row is None:
            raise TrajectoryNotFoundError(trajectory_id)
        configs = (
            await conn.execute(
                sa.select(self.t.model_configs.c.workload, self.t.model_configs.c.model_config_hash).where(
                    self.t.model_configs.c.trajectory_id == trajectory_id
                )
            )
        ).all()
        summary = _row(row)
        return Trajectory(
            schema_version=row["schema_version"],
            trajectory_id=str(row["id"]),
            task_id=row["task_id"],
            agent_version_hash=row["agent_version_hash"],
            learning_policy_id=row["learning_policy_id"],
            model_config_hashes={Workload(w): h for w, h in configs},
            memory_snapshot_id=row["memory_snapshot_id"],
            experiment_id=row["experiment_id"],
            purpose=summary.purpose,
            seed=row["seed"],
            repeat_idx=row["repeat_idx"],
            repository=RepositoryRef.model_validate(row["repository"]),
            limits=ExecutionLimits.model_validate(row["limits"]),
            sandbox_image_id=row["sandbox_image_id"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            outcome=summary.outcome,
            visible_tests=summary.visible_tests,
            final_patch_ref=row["final_patch_ref"],
            recording_ref=row["recording_ref"],
            usage=summary.usage,
            cost_usd=row["cost_usd"],
            wall_ms=row["wall_ms"],
            sandbox_ms=row["sandbox_ms"],
            events=await self._events(conn, trajectory_id, None),
        )

    async def _events(
        self, conn: AsyncConnection, trajectory_id: str, types: Sequence[str] | None
    ) -> tuple[TrajectoryEvent, ...]:
        e = self.t.events.c
        stmt = sa.select(e.payload).where(e.trajectory_id == trajectory_id)
        if types is not None:
            stmt = stmt.where(e.type.in_(list(types)))
        rows = (await conn.execute(stmt.order_by(e.seq))).scalars().all()
        return tuple(TRAJECTORY_EVENT_ADAPTER.validate_python(p) for p in rows)


class PostgresEventSink:
    """Streams events into the store as the runtime emits them (implements the ``EventSink`` protocol)."""

    def __init__(self, store: TrajectoryStore, pending: _Pending, artifacts: TrackingArtifactStore) -> None:
        self._store = store
        self._p = pending
        self._artifacts = artifacts
        self.events: list[TrajectoryEvent] = []
        """The events stored so far, in order (each one committed before ``emit`` returns)."""

    @property
    def trajectory_id(self) -> str | None:
        return self._p.trajectory_id

    @property
    def started_at(self) -> datetime:
        """When the trajectory started: the timestamp of its first event (use it to assemble the trajectory)."""
        if self._p.started_at is None:
            raise SinkError("no event has been emitted yet")
        return self._p.started_at

    async def emit(self, event: TrajectoryEvent) -> None:
        p = self._p
        if p.closed:
            raise SinkError("trajectory already finalised")
        if event.seq != p.count:
            raise SinkError(f"expected seq {p.count}, got {event.seq}")
        if p.trajectory_id is not None and event.trajectory_id != p.trajectory_id:
            raise SinkError("event belongs to a different trajectory")
        refs = [r for r in event_artifact_refs(event) if r not in p.registered]
        missing = [r for r in refs if r not in self._artifacts.records]
        if missing:
            raise SinkError(f"event {event.seq} refers to artifacts this run never stored: {missing}")
        async with self._store.engine.begin() as conn:
            await self._store.register_artifacts([self._artifacts.records[r] for r in refs], conn)
            if p.trajectory_id is None:
                p.started_at = event.ts
                await self._store._insert_header(conn, event.trajectory_id, p)
            await self._store._insert_event(conn, event)
        p.trajectory_id = event.trajectory_id
        p.registered.update(refs)
        p.count += 1
        self.events.append(event)

    async def finalize(self, outcome: RunOutcome) -> str:
        if self._p.trajectory_id is None:
            raise SinkError("cannot finalise an empty trajectory")
        self._p.closed = True
        return self._p.trajectory_id


def _dump(event: TrajectoryEvent) -> Any:
    return TRAJECTORY_EVENT_ADAPTER.dump_python(event, mode="json")


def _header_of(t: Trajectory) -> TrajectoryHeader:
    return TrajectoryHeader(
        task_id=t.task_id,
        agent_version_hash=t.agent_version_hash,
        model_config_hashes=dict(t.model_config_hashes),
        purpose=t.purpose,
        seed=t.seed,
        repository=t.repository,
        limits=t.limits,
        learning_policy_id=t.learning_policy_id,
        memory_snapshot_id=t.memory_snapshot_id,
        experiment_id=t.experiment_id,
        repeat_idx=t.repeat_idx,
    )


def _row(r: Any) -> TrajectoryRow:
    tests = (
        None
        if r["visible_passed"] is None
        else TestSummary(
            passed=r["visible_passed"],
            failed=r["visible_failed"],
            errors=r["visible_errors"],
            skipped=r["visible_skipped"],
        )
    )
    return TrajectoryRow(
        trajectory_id=str(r["id"]),
        task_id=r["task_id"],
        purpose=RunPurpose(r["purpose"]),
        agent_version_hash=r["agent_version_hash"],
        experiment_id=r["experiment_id"],
        started_at=r["started_at"],
        ended_at=r["ended_at"],
        outcome=None if r["outcome"] is None else RunOutcome(r["outcome"]),
        finalized=r["finalized"],
        visible_tests=tests,
        usage=Usage(
            prompt_tokens=r["tokens_prompt"],
            completion_tokens=r["tokens_completion"],
            cached_tokens=r["tokens_cached"],
            reasoning_tokens=r["tokens_reasoning"],
        ),
        cost_usd=r["cost_usd"],
        wall_ms=r["wall_ms"],
    )
