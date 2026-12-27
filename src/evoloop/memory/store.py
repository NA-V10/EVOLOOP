"""Memory store: versioned, provenance-tracked memory items in Postgres, indexed in Qdrant (architecture.md 4.5).

Guarantees (the database enforces the first four too, ADR-022):

* every item has provenance; provenance sources exist, and trajectories among them are finalized train or
  skill-trial runs, never pilot or sealed ones;
* items are immutable: a change is a new version that supersedes the previous one of its lineage; the only
  updates are status transitions out of ``active`` (superseded, expired, deprecated), each audited;
* every retrieval is logged with the ranked item versions it returned and their scores;
* snapshots freeze exactly which item versions a run may see, so evaluation conditions are identical;
* duplicates are not stored twice: an exact (normalised content) duplicate of an active item, or for knowledge
  (semantic, procedural) a near duplicate (cosine at or above ``near_duplicate``), adds the new evidence to the
  existing item as ``supports`` links.

Retrieval ranks with the vector index, then re-reads every hit from Postgres, so an index that lags behind (a crash
between commit and index write) can only lose recall until :meth:`MemoryStore.reindex`, never return a retired item
or text that differs from the source of truth.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from evoloop.contracts.base import canonical_json, sha256_hex
from evoloop.contracts.enums import MemoryStatus, MemoryType, ProvenanceRelation, ProvenanceSource
from evoloop.contracts.ids import new_id
from evoloop.contracts.memory import (
    MEMORY_ITEM_ADAPTER,
    EpisodicMemoryItem,
    ImprovementMemoryItem,
    MemoryItem,
    MemorySnapshot,
    ProceduralMemoryItem,
    RetrievalQuery,
    RetrievalResult,
    RetrievedItem,
    SemanticKnowledgeItem,
)
from evoloop.contracts.skill import ProvenanceRef
from evoloop.db.tables import (
    cluster_members,
    experiences,
    memory_items,
    memory_snapshot_items,
    memory_snapshots,
    provenance_links,
    retrieval_logs,
)
from evoloop.memory.embedding import Embedder
from evoloop.memory.vector import IndexedPoint, QdrantIndex, label

NEAR_DUPLICATE = 0.95
NEAR_DEDUP_TYPES = frozenset({MemoryType.SEMANTIC, MemoryType.PROCEDURAL})
"""Knowledge is deduplicated by meaning; episodes and improvement records are distinct events, deduplicated only
exactly (same trajectory or episode and same text)."""
RETIRED = (MemoryStatus.EXPIRED, MemoryStatus.DEPRECATED)
TEXT_LIMIT = 4_000


class MemoryStoreError(ValueError):
    pass


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def render(item: MemoryItem) -> str:
    """The text that is embedded and injected into the agent context."""
    match item:
        case EpisodicMemoryItem():
            return item.summary
        case SemanticKnowledgeItem():
            return item.statement
        case ProceduralMemoryItem():
            return f"{item.skill.name}: {item.skill.description} (when: {item.skill.trigger.description})"
        case ImprovementMemoryItem():
            return item.summary


def content_key(item: MemoryItem) -> str:
    """Hash of what the item says (not of its ids, confidence, provenance or validity), for exact dedup."""
    match item:
        case EpisodicMemoryItem():
            content: Any = [item.trajectory_id, _norm(item.summary)]
        case SemanticKnowledgeItem():
            content = [_norm(item.statement), item.applicability.model_dump(mode="json")]
        case ProceduralMemoryItem():
            content = [item.skill.name, item.skill.content_hash()]
        case ImprovementMemoryItem():
            content = [item.episode_id, _norm(item.summary)]
    return "sha256:" + sha256_hex(canonical_json([item.memory_type, content]))


def labels(item: MemoryItem) -> tuple[str, ...]:
    """Filterable labels (``RetrievalQuery.filters`` key=value pairs)."""
    out: list[str] = []
    match item:
        case EpisodicMemoryItem():
            out += [label("task", item.task_id), label("outcome", item.outcome.value)]
            if item.passed is not None:
                out.append(label("passed", str(item.passed).lower()))
        case SemanticKnowledgeItem():
            a = item.applicability
            out += [label("category", c.value) for c in a.categories]
            out += [label("family", f) for f in a.families] + [label("tag", t) for t in a.tags]
        case ProceduralMemoryItem():
            t = item.skill.trigger
            out += [label("category", c.value) for c in t.categories] + [label("family", f) for f in t.families]
        case ImprovementMemoryItem():
            out.append(label("strategy", item.strategy.value))
    return tuple(sorted(set(out)))


def concealed(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def scope_label(scope: str | None) -> str:
    """Index label of an item's experiment scope ("-" for unscoped items)."""
    return label("scope", scope or "-")


@dataclass(frozen=True)
class AddResult:
    item_id: str
    created: bool
    duplicate_of: str | None = None
    similarity: float | None = None


@dataclass(frozen=True)
class Trace:
    item_id: str
    trajectory_ids: frozenset[str]
    experience_ids: frozenset[str]
    cluster_ids: frozenset[str]
    item_ids: frozenset[str] = field(default=frozenset())
    """Knowledge items reached on the way (provenance of type ``knowledge``)."""


class MemoryStore:
    def __init__(
        self,
        engine: AsyncEngine,
        index: QdrantIndex,
        embedder: Embedder,
        *,
        near_duplicate: float | None = NEAR_DUPLICATE,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        id_factory: Callable[[], str] = new_id,
    ) -> None:
        if index.embedder_id != embedder.embedder_id or index.dim != embedder.dim:
            raise MemoryStoreError("the index was built for a different embedder")
        self.engine = engine
        self.index = index
        self.embedder = embedder
        self.near_duplicate = near_duplicate
        self._clock = clock
        self._new_id = id_factory

    # ------------------------------------------------------------ writes

    async def add(self, item: MemoryItem, scope: str | None = None) -> AddResult:
        """Store a new lineage (version 1), unless it duplicates an active item of the same ``scope``: then add its
        evidence there. ``scope`` is the experiment id (None: unscoped); memory never crosses scopes."""
        if item.version != 1 or item.supersedes is not None:
            raise MemoryStoreError("add() stores version 1 of a new lineage; use supersede() for new versions")
        if item.status is not MemoryStatus.ACTIVE:
            raise MemoryStoreError("a new memory item is active")
        text, key = render(item), content_key(item)
        vector = self.embedder.embed([text])[0]
        memory_type = MemoryType(item.memory_type)
        async with self.engine.begin() as conn:
            dup = (
                await conn.execute(
                    sa.select(memory_items.c.id)
                    .where(
                        memory_items.c.memory_type == memory_type.value,
                        memory_items.c.content_hash == key,
                        memory_items.c.status == MemoryStatus.ACTIVE.value,
                        memory_items.c.scope.is_not_distinct_from(scope),
                    )
                    .order_by(memory_items.c.created_at, memory_items.c.id)
                    .limit(1)
                )
            ).scalar()
            similarity = 1.0 if dup is not None else None
            if dup is None and self.near_duplicate is not None and memory_type in NEAR_DEDUP_TYPES and any(vector):
                for hit in await self.index.search(memory_type, vector, 3, labels=[scope_label(scope)]):
                    if hit.score >= self.near_duplicate and await self._is_active(conn, hit.item_id):
                        dup, similarity = hit.item_id, hit.score
                        break
            if dup is not None:
                await self._link(conn, str(dup), item.provenance, as_support=True)
                return AddResult(str(dup), created=False, duplicate_of=str(dup), similarity=similarity)
            await self._insert(conn, item, text, key, scope)
        await self.index.upsert([self._point(item, vector, scope)])
        return AddResult(item.item_id, created=True)

    async def supersede(self, old_item_id: str, new: MemoryItem) -> MemoryItem:
        """Store ``new`` as the next version of ``old_item_id``'s lineage and mark the old version superseded."""
        old = await self.get(old_item_id)
        if old.status is not MemoryStatus.ACTIVE:
            raise MemoryStoreError(f"memory item {old_item_id} is {old.status}, not active")
        if (new.memory_type, new.lineage_id, new.version, new.supersedes) != (
            old.memory_type,
            old.lineage_id,
            old.version + 1,
            old.item_id,
        ):
            raise MemoryStoreError("a new version keeps type and lineage, increments version and supersedes the old")
        text, key = render(new), content_key(new)
        vector = self.embedder.embed([text])[0]
        scope = await self.scope_of(old_item_id)
        async with self.engine.begin() as conn:
            await self._insert(conn, new, text, key, scope)
            await self._set_status(conn, old_item_id, MemoryStatus.SUPERSEDED, new.valid_from)
        memory_type = MemoryType(new.memory_type)
        await self.index.upsert([self._point(new, vector, scope)])
        await self.index.set_status(memory_type, [old_item_id], MemoryStatus.SUPERSEDED)
        return new

    async def retire(self, item_id: str, status: MemoryStatus, at: datetime | None = None) -> None:
        """Expire or deprecate an active item. Its row and provenance stay; retrieval no longer returns it."""
        if status not in RETIRED:
            raise MemoryStoreError(f"retire() sets one of {[s.value for s in RETIRED]}")
        item = await self.get(item_id)
        if item.status is not MemoryStatus.ACTIVE:
            raise MemoryStoreError(f"memory item {item_id} is {item.status}, not active")
        async with self.engine.begin() as conn:
            await self._set_status(conn, item_id, status, at or self._clock())
        await self.index.set_status(MemoryType(item.memory_type), [item_id], status)

    async def snapshot(
        self, memory_types: Sequence[MemoryType] | None = None, scope: str | None = None
    ) -> MemorySnapshot:
        """Freeze the active item versions of ``scope`` (of ``memory_types``, default all) for a run or an evaluation.
        An empty ``memory_types`` gives an empty snapshot (a run that may see no memory)."""
        types = [t.value for t in (tuple(MemoryType) if memory_types is None else memory_types)]
        async with self.engine.begin() as conn:
            rows = (
                await conn.execute(
                    sa.select(memory_items.c.id, memory_items.c.version)
                    .where(
                        memory_items.c.status == MemoryStatus.ACTIVE.value,
                        memory_items.c.memory_type.in_(types),
                        memory_items.c.scope.is_not_distinct_from(scope),
                    )
                    .order_by(memory_items.c.id)
                )
            ).all()
            versions = tuple((str(r.id), int(r.version)) for r in rows)
            snap = MemorySnapshot(snapshot_id=self._new_id(), item_versions=versions, item_count=len(versions))
            await conn.execute(
                insert(memory_snapshots).values(
                    id=snap.snapshot_id,
                    items_hash="sha256:" + sha256_hex(canonical_json([list(v) for v in versions])),
                    item_count=snap.item_count,
                )
            )
            if versions:
                await conn.execute(
                    insert(memory_snapshot_items).values(
                        [{"snapshot_id": snap.snapshot_id, "item_id": i} for i, _ in versions]
                    )
                )
        return snap

    # ------------------------------------------------------------ reads

    async def get(self, item_id: str) -> MemoryItem:
        async with self.engine.connect() as conn:
            row = (
                await conn.execute(
                    sa.select(memory_items.c.payload, memory_items.c.status, memory_items.c.valid_to).where(
                        memory_items.c.id == item_id
                    )
                )
            ).first()
        if row is None:
            raise MemoryStoreError(f"memory item {item_id} does not exist")
        return self._item(row)

    async def get_snapshot(self, snapshot_id: str) -> MemorySnapshot:
        async with self.engine.connect() as conn:
            return await self._snapshot(conn, snapshot_id)

    async def retrieve(self, query: RetrievalQuery, *, conceal_query: bool = False) -> RetrievalResult:
        """Rank items for ``query`` and log the retrieval. Snapshot queries see exactly the snapshot's items.

        With ``conceal_query`` the log keeps only the sha256 of the query text (test-phase runs: the learner can read
        the log, and the query text is a test task's statement).
        """
        vector = self.embedder.embed([query.text])[0]
        filters = [label(k, v) for k, v in sorted(query.filters.items())]
        async with self.engine.begin() as conn:
            only_ids: list[str] | None = None
            if query.snapshot_id is not None:
                only_ids = [i for i, _ in (await self._snapshot(conn, query.snapshot_id)).item_versions]
            hits = []
            if any(vector):
                for memory_type in dict.fromkeys(query.memory_types):
                    hits += await self.index.search(memory_type, vector, query.k, labels=filters, only_ids=only_ids)
            rows = {}
            if hits:
                found = await conn.execute(
                    sa.select(
                        memory_items.c.id,
                        memory_items.c.version,
                        memory_items.c.memory_type,
                        memory_items.c.status,
                        memory_items.c.text,
                    ).where(memory_items.c.id.in_([h.item_id for h in hits]))
                )
                rows = {str(r.id): r for r in found}
            ranked: list[RetrievedItem] = []
            for hit in sorted(hits, key=lambda h: (-h.score, h.item_id)):
                row = rows.get(hit.item_id)
                score = min(1.0, max(0.0, hit.score))
                if row is None or score < query.min_score:
                    continue
                if only_ids is None and row.status != MemoryStatus.ACTIVE.value:
                    continue  # the index lags behind a status change: Postgres decides
                ranked.append(
                    RetrievedItem(
                        item_id=hit.item_id,
                        version=int(row.version),
                        memory_type=MemoryType(row.memory_type),
                        score=score,
                        text=str(row.text)[:TEXT_LIMIT],
                    )
                )
            ranked = ranked[: query.k]
            result = RetrievalResult(retrieval_id=self._new_id(), query=query, items=tuple(ranked))
            await conn.execute(
                insert(retrieval_logs).values(
                    id=result.retrieval_id,
                    snapshot_id=query.snapshot_id,
                    query_text=concealed(query.text) if conceal_query else query.text,
                    memory_types=[t.value for t in query.memory_types],
                    filters=dict(query.filters),
                    k=query.k,
                    min_score=query.min_score,
                    embedder=self.embedder.embedder_id,
                    item_ids=[i.item_id for i in ranked],
                    scores=[i.score for i in ranked],
                )
            )
        return result

    async def trace(self, item_id: str) -> Trace:
        """Follow provenance back to trajectories (through experiences, clusters and other knowledge items)."""
        trajectories: set[str] = set()
        exps: set[str] = set()
        clusters: set[str] = set()
        items: set[str] = set()
        seen: set[str] = set()
        frontier = [item_id]
        async with self.engine.connect() as conn:
            while frontier:
                current = frontier.pop()
                if current in seen:
                    continue
                seen.add(current)
                links = await conn.execute(
                    sa.select(provenance_links.c.source_type, provenance_links.c.source_id).where(
                        provenance_links.c.item_id == current,
                        provenance_links.c.relation != ProvenanceRelation.CONTRADICTS.value,
                    )
                )
                for source_type, source_id in links:
                    match ProvenanceSource(source_type):
                        case ProvenanceSource.TRAJECTORY:
                            trajectories.add(source_id)
                        case ProvenanceSource.EXPERIENCE:
                            exps.add(source_id)
                        case ProvenanceSource.CLUSTER:
                            clusters.add(source_id)
                        case ProvenanceSource.KNOWLEDGE:
                            items.add(source_id)
                            frontier.append(source_id)
                        case _:
                            pass
            if clusters:
                members = await conn.execute(
                    sa.select(cluster_members.c.experience_id).where(cluster_members.c.cluster_id.in_(clusters))
                )
                exps.update(str(m) for (m,) in members)
            if exps:
                found = await conn.execute(sa.select(experiences.c.trajectory_id).where(experiences.c.id.in_(exps)))
                trajectories.update(str(t) for (t,) in found)
        return Trace(item_id, frozenset(trajectories), frozenset(exps), frozenset(clusters), frozenset(items))

    async def reindex(self, memory_types: Sequence[MemoryType] | None = None, batch: int = 256) -> dict[str, int]:
        """Rebuild the vector index from Postgres (all versions; status in the payload). Returns counts by type."""
        counts: dict[str, int] = {}
        for memory_type in memory_types or tuple(MemoryType):
            await self.index.drop(memory_type)
            await self.index.ensure(memory_type)
            counts[memory_type.value] = 0
            after = ""
            while True:
                async with self.engine.connect() as conn:
                    rows = (
                        await conn.execute(
                            sa.select(
                                memory_items.c.payload,
                                memory_items.c.status,
                                memory_items.c.valid_to,
                                memory_items.c.scope,
                            )
                            .where(
                                memory_items.c.memory_type == memory_type.value,
                                sa.cast(memory_items.c.id, sa.Text) > after,
                            )
                            .order_by(sa.cast(memory_items.c.id, sa.Text))
                            .limit(batch)
                        )
                    ).all()
                if not rows:
                    break
                items = [self._item(r) for r in rows]
                vectors = self.embedder.embed([render(i) for i in items])
                await self.index.upsert(
                    self._point(i, v, r.scope) for i, v, r in zip(items, vectors, rows, strict=True)
                )
                counts[memory_type.value] += len(items)
                after = items[-1].item_id
        return counts

    # ------------------------------------------------------------ internals

    def _item(self, row: Any) -> MemoryItem:
        payload = dict(row.payload)
        payload["status"] = row.status
        payload["valid_to"] = None if row.valid_to is None else row.valid_to.isoformat()
        return MEMORY_ITEM_ADAPTER.validate_python(payload)

    async def scope_of(self, item_id: str) -> str | None:
        async with self.engine.connect() as conn:
            row = (await conn.execute(sa.select(memory_items.c.scope).where(memory_items.c.id == item_id))).first()
        if row is None:
            raise MemoryStoreError(f"memory item {item_id} does not exist")
        return None if row.scope is None else str(row.scope)

    def _point(self, item: MemoryItem, vector: Sequence[float], scope: str | None) -> IndexedPoint:
        return IndexedPoint(
            item_id=item.item_id,
            memory_type=MemoryType(item.memory_type),
            lineage_id=item.lineage_id,
            version=item.version,
            status=item.status,
            labels=(*labels(item), scope_label(scope)),
            vector=vector,
        )

    async def _snapshot(self, conn: AsyncConnection, snapshot_id: str) -> MemorySnapshot:
        exists = (
            await conn.execute(sa.select(memory_snapshots.c.id).where(memory_snapshots.c.id == snapshot_id))
        ).first()
        if exists is None:
            raise MemoryStoreError(f"memory snapshot {snapshot_id} does not exist")
        rows = (
            await conn.execute(
                sa.select(memory_items.c.id, memory_items.c.version)
                .join(memory_snapshot_items, memory_snapshot_items.c.item_id == memory_items.c.id)
                .where(memory_snapshot_items.c.snapshot_id == snapshot_id)
                .order_by(memory_items.c.id)
            )
        ).all()
        versions = tuple((str(r.id), int(r.version)) for r in rows)
        return MemorySnapshot(snapshot_id=snapshot_id, item_versions=versions, item_count=len(versions))

    async def _is_active(self, conn: AsyncConnection, item_id: str) -> bool:
        status = (await conn.execute(sa.select(memory_items.c.status).where(memory_items.c.id == item_id))).scalar()
        return status == MemoryStatus.ACTIVE.value

    async def _insert(self, conn: AsyncConnection, item: MemoryItem, text: str, key: str, scope: str | None) -> None:
        await conn.execute(
            insert(memory_items).values(
                id=item.item_id,
                lineage_id=item.lineage_id,
                version=item.version,
                memory_type=item.memory_type,
                status=item.status.value,
                confidence=item.confidence,
                created_by=item.created_by,
                valid_from=item.valid_from,
                valid_to=item.valid_to,
                supersedes=item.supersedes,
                content_hash=key,
                text=text,
                payload=MEMORY_ITEM_ADAPTER.dump_python(item, mode="json"),
                scope=scope,
            )
        )
        await self._link(conn, item.item_id, item.provenance, as_support=False)

    async def _link(
        self, conn: AsyncConnection, item_id: str, refs: Sequence[ProvenanceRef], *, as_support: bool
    ) -> None:
        def relation(ref: ProvenanceRef) -> str:
            if as_support and ref.relation is ProvenanceRelation.DERIVED_FROM:
                return ProvenanceRelation.SUPPORTS.value
            return ref.relation.value

        values = [
            {"item_id": item_id, "source_type": r.source_type.value, "source_id": r.source_id, "relation": relation(r)}
            for r in refs
        ]
        await conn.execute(insert(provenance_links).values(values).on_conflict_do_nothing())

    async def _set_status(self, conn: AsyncConnection, item_id: str, status: MemoryStatus, at: datetime) -> None:
        done = await conn.execute(
            sa.update(memory_items)
            .where(memory_items.c.id == item_id, memory_items.c.status == MemoryStatus.ACTIVE.value)
            .values(status=status.value, valid_to=at)
        )
        if done.rowcount != 1:
            raise MemoryStoreError(f"memory item {item_id} is no longer active")


class SnapshotMemoryView:
    """The runtime's read-only view of memory: every retrieval is pinned to one frozen snapshot and logged.

    ``conceal_query`` logs only a hash of each query (see :meth:`MemoryStore.retrieve`); use it for evaluation runs.
    """

    def __init__(self, store: MemoryStore, snapshot_id: str, *, conceal_query: bool = False) -> None:
        self._store = store
        self._snapshot_id = snapshot_id
        self._conceal = conceal_query

    @property
    def snapshot_id(self) -> str | None:
        return self._snapshot_id

    async def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        pinned = query.model_copy(update={"snapshot_id": self._snapshot_id})
        return await self._store.retrieve(pinned, conceal_query=self._conceal)
