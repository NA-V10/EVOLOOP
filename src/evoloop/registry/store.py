"""Postgres-backed agent version registry (architecture.md section 4.9, data-model.md "Agents, versions, lineage").

Versions are content-addressed and immutable (DB trigger): registering the same bundle twice returns the same
version. "Which version is current" is a separate pointer per (experiment, agent); moving it, rollback included,
never touches a version row, and a trigger mirrors every pointer change into ``audit.audit_log``.

Since M6 (ADR-025) a pointer moves only together with a :class:`Promotion` record written in the same transaction:
``initialize`` sets the first pointer, the evaluation engine's promotion gate promotes, and :meth:`rollback` goes
back to an ancestor. The database refuses any other move, and refuses the learner role outright, so these methods
need an engine connected as the evaluation role or the human operator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from evoloop.contracts.enums import PromotionKind
from evoloop.contracts.evaluation import Promotion
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.ids import new_id
from evoloop.contracts.model import ModelConfig
from evoloop.contracts.protocols import AgentRegistry
from evoloop.db.engine import transaction
from evoloop.db.tables import active_pointers, agent_lineage, agent_versions, agents, model_configs, promotions

Origin = Literal["seed", "evolution", "manual", "rollback", "overlay"]
Relation = Literal["mutation", "manual", "rollback", "overlay"]


class RegistryError(LookupError):
    pass


@dataclass(frozen=True)
class LineageEdge:
    parent_hash: str
    child_hash: str
    relation: str
    candidate_id: str | None
    depth: int
    """1 for direct edges of the version asked about, 2 for the next step, and so on."""


MAX_LINEAGE_DEPTH = 1_000


class PostgresRegistry:
    def __init__(self, engine: AsyncEngine) -> None:
        self.engine = engine

    # ------------------------------------------------------------ model configs

    async def register_model_config(self, config: ModelConfig, conn: AsyncConnection | None = None) -> str:
        digest = config.content_hash()
        stmt = (
            insert(model_configs)
            .values(
                id=new_id(),
                content_hash=digest,
                workload=str(config.workload),
                provider=config.provider,
                model_id=config.model_id,
                params=config.model_dump(mode="json"),
                pricing_version=config.pricing.version,
            )
            .on_conflict_do_nothing(index_elements=["content_hash"])
        )
        await self._run(stmt, conn)
        return digest

    async def model_config(self, content_hash: str) -> ModelConfig:
        async with self.engine.connect() as conn:
            row = (
                await conn.execute(
                    sa.select(model_configs.c.params).where(model_configs.c.content_hash == content_hash)
                )
            ).first()
        if row is None:
            raise RegistryError(f"model config {content_hash} is not registered")
        return ModelConfig.model_validate(row.params)

    # ------------------------------------------------------------ versions and lineage

    async def register(
        self,
        bundle: HarnessBundle,
        parent_hash: str | None = None,
        *,
        origin: Origin = "manual",
        generation: int = 0,
        git_commit: str | None = None,
        relation: Relation = "mutation",
        candidate_id: str | None = None,
        conn: AsyncConnection | None = None,
    ) -> str:
        """Store an immutable version (idempotent) and, given ``parent_hash``, its lineage edge. Returns the hash."""
        digest = bundle.content_hash()
        if parent_hash == digest:
            raise RegistryError("a version cannot be its own parent")
        async with transaction(self.engine, conn) as c:
            await c.execute(
                insert(agent_versions)
                .values(
                    id=new_id(),
                    content_hash=digest,
                    harness_schema_version=bundle.schema_version,
                    harness_bundle=bundle.model_dump(mode="json"),
                    git_commit=git_commit,
                    skill_snapshot_id=bundle.skills.snapshot_id,
                    origin=origin,
                    generation=generation,
                )
                .on_conflict_do_nothing(index_elements=["content_hash"])
            )
            if parent_hash is not None:
                parent_id = await self._version_id(c, parent_hash)
                child_id = await self._version_id(c, digest)
                await c.execute(
                    insert(agent_lineage)
                    .values(
                        parent_version_id=parent_id,
                        child_version_id=child_id,
                        candidate_id=candidate_id,
                        relation=relation,
                    )
                    .on_conflict_do_nothing()
                )
        return digest

    async def get(self, version_hash: str) -> HarnessBundle:
        async with self.engine.connect() as conn:
            row = (
                await conn.execute(
                    sa.select(agent_versions.c.harness_bundle).where(agent_versions.c.content_hash == version_hash)
                )
            ).first()
        if row is None:
            raise RegistryError(f"agent version {version_hash} is not registered")
        bundle = HarnessBundle.model_validate(row.harness_bundle)
        if bundle.content_hash() != version_hash:
            raise RegistryError(f"agent version {version_hash} does not match its stored bundle")
        return bundle

    async def parent_of(self, version_hash: str) -> str | None:
        """The parent of a version. Versions with several parents (manual merges) are refused rather than guessed."""
        parent = agent_versions.alias("parent")
        child = agent_versions.alias("child")
        stmt = (
            sa.select(parent.c.content_hash)
            .select_from(
                agent_lineage.join(parent, agent_lineage.c.parent_version_id == parent.c.id).join(
                    child, agent_lineage.c.child_version_id == child.c.id
                )
            )
            .where(child.c.content_hash == version_hash)
        )
        async with self.engine.connect() as conn:
            await self._version_id(conn, version_hash)
            rows = (await conn.execute(stmt)).scalars().all()
        if len(rows) > 1:
            raise RegistryError(f"agent version {version_hash} has {len(rows)} parents")
        return rows[0] if rows else None

    async def lineage(self, version_hash: str, direction: Literal["ancestors", "descendants"]) -> list[LineageEdge]:
        """Every lineage edge above (ancestors) or below (descendants) a version, nearest first."""
        up = direction == "ancestors"
        near = "child_version_id" if up else "parent_version_id"
        stmt = sa.text(
            f"""
            WITH RECURSIVE walk(parent_id, child_id, relation, candidate_id, depth) AS (
                SELECT parent_version_id, child_version_id, relation, candidate_id, 1
                FROM core.agent_lineage WHERE {near} = :start
                UNION
                SELECT l.parent_version_id, l.child_version_id, l.relation, l.candidate_id, w.depth + 1
                FROM core.agent_lineage l JOIN walk w ON l.{near} = w.{"parent_id" if up else "child_id"}
                WHERE w.depth < :max_depth
            )
            SELECT p.content_hash AS parent_hash, c.content_hash AS child_hash, w.relation, w.candidate_id,
                   min(w.depth) AS depth
            FROM walk w
            JOIN core.agent_versions p ON p.id = w.parent_id
            JOIN core.agent_versions c ON c.id = w.child_id
            GROUP BY 1, 2, 3, 4
            ORDER BY depth, parent_hash, child_hash
            """  # noqa: S608 - only fixed column names are interpolated
        )
        async with self.engine.connect() as conn:
            start = await self._version_id(conn, version_hash)
            rows = (await conn.execute(stmt, {"start": start, "max_depth": MAX_LINEAGE_DEPTH})).all()
        return [
            LineageEdge(
                str(r.parent_hash), str(r.child_hash), str(r.relation), r.candidate_id and str(r.candidate_id), r.depth
            )
            for r in rows
        ]

    # ------------------------------------------------------------ agents and active pointers

    async def ensure_agent(self, name: str, description: str = "", experiment_id: str | None = None) -> str:
        async with self.engine.begin() as conn:
            await conn.execute(
                insert(agents)
                .values(id=new_id(), name=name, description=description, experiment_id=experiment_id)
                .on_conflict_do_nothing(index_elements=["name"])
            )
            return str((await conn.execute(sa.select(agents.c.id).where(agents.c.name == name))).scalar_one())

    async def agent_id(self, name: str) -> str | None:
        async with self.engine.connect() as conn:
            found = (await conn.execute(sa.select(agents.c.id).where(agents.c.name == name))).scalar_one_or_none()
        return None if found is None else str(found)

    async def initialize(
        self, experiment_id: str, agent_id: str, version_hash: str, reason: str, *, promotion_id: str | None = None
    ) -> Promotion:
        """Set the first active version of (experiment, agent), with its ``initialize`` record."""
        record = Promotion(
            promotion_id=promotion_id or new_id(),
            kind=PromotionKind.INITIALIZE,
            experiment_id=experiment_id,
            agent_id=agent_id,
            to_version_hash=version_hash,
            reason=reason,
        )
        async with self.engine.begin() as conn:
            version_id = await self._version_id(conn, version_hash)
            await record_promotion(conn, record)
            await conn.execute(
                insert(active_pointers).values(experiment_id=experiment_id, agent_id=agent_id, version_id=version_id)
            )
        return record

    async def active(self, experiment_id: str, agent_id: str) -> str | None:
        stmt = (
            sa.select(agent_versions.c.content_hash)
            .select_from(active_pointers.join(agent_versions, active_pointers.c.version_id == agent_versions.c.id))
            .where(active_pointers.c.experiment_id == experiment_id, active_pointers.c.agent_id == agent_id)
        )
        async with self.engine.connect() as conn:
            return (await conn.execute(stmt)).scalar_one_or_none()

    async def rollback(
        self,
        experiment_id: str,
        agent_id: str,
        reason: str,
        *,
        to_version_hash: str | None = None,
        promotion_id: str | None = None,
    ) -> Promotion:
        """Point (experiment, agent) back at an ancestor of its active version (default: the parent). Versions are
        never modified; the move is recorded as a ``rollback`` promotion record."""
        current = await self.active(experiment_id, agent_id)
        if current is None:
            raise RegistryError(f"no active version for {experiment_id}/{agent_id}")
        target = to_version_hash
        if target is None:
            target = await self.parent_of(current)
            if target is None:
                raise RegistryError(f"active version {current} has no parent to roll back to")
        elif target not in {e.parent_hash for e in await self.lineage(current, "ancestors")}:
            raise RegistryError(f"{target} is not an ancestor of the active version {current}")
        record = Promotion(
            promotion_id=promotion_id or new_id(),
            kind=PromotionKind.ROLLBACK,
            experiment_id=experiment_id,
            agent_id=agent_id,
            from_version_hash=current,
            to_version_hash=target,
            reason=reason,
        )
        async with self.engine.begin() as conn:
            await record_promotion(conn, record)
            await move_pointer(conn, experiment_id, agent_id, current, target)
        return record

    async def adopt_skills(
        self, experiment_id: str, agent_id: str, from_hash: str, to_hash: str, reason: str
    ) -> Promotion:
        """Move the pointer to the same harness with a new snapshot of validated skills (the database checks both)."""
        record = Promotion(
            promotion_id=new_id(),
            kind=PromotionKind.SKILLS,
            experiment_id=experiment_id,
            agent_id=agent_id,
            from_version_hash=from_hash,
            to_version_hash=to_hash,
            reason=reason,
        )
        async with self.engine.begin() as conn:
            await record_promotion(conn, record)
            await move_pointer(conn, experiment_id, agent_id, from_hash, to_hash)
        return record

    async def promotions(self, experiment_id: str | None = None, agent_id: str | None = None) -> list[Promotion]:
        """Promotion records, oldest first."""
        stmt = sa.select(promotions.c.payload).order_by(promotions.c.created_at, promotions.c.id)
        if experiment_id is not None:
            stmt = stmt.where(promotions.c.experiment_id == experiment_id)
        if agent_id is not None:
            stmt = stmt.where(promotions.c.agent_id == agent_id)
        async with self.engine.connect() as conn:
            rows = (await conn.execute(stmt)).scalars().all()
        return [Promotion.model_validate(r) for r in rows]

    # ------------------------------------------------------------ helpers

    @staticmethod
    async def _version_id(conn: AsyncConnection, version_hash: str) -> str:
        row = (
            await conn.execute(sa.select(agent_versions.c.id).where(agent_versions.c.content_hash == version_hash))
        ).first()
        if row is None:
            raise RegistryError(f"agent version {version_hash} is not registered")
        return str(row.id)

    async def _run(self, stmt: sa.Executable, conn: AsyncConnection | None) -> None:
        async with transaction(self.engine, conn) as c:
            await c.execute(stmt)


async def record_promotion(conn: AsyncConnection, record: Promotion) -> None:
    """Insert a promotion record (the database checks it against candidates, comparisons and the pointer)."""
    await conn.execute(
        sa.insert(promotions).values(
            id=record.promotion_id,
            kind=record.kind.value,
            experiment_id=record.experiment_id,
            agent_id=record.agent_id,
            candidate_id=record.candidate_id,
            from_version_hash=record.from_version_hash,
            to_version_hash=record.to_version_hash,
            comparison_ids=list(record.comparison_ids),
            rule_hash=record.rule_hash,
            reason=record.reason,
            payload=record.model_dump(mode="json"),
        )
    )


async def move_pointer(conn: AsyncConnection, experiment_id: str, agent_id: str, from_hash: str, to_hash: str) -> None:
    """Move the pointer from ``from_hash`` to ``to_hash``; refuses if it no longer points at ``from_hash``."""
    from_id = await PostgresRegistry._version_id(conn, from_hash)
    to_id = await PostgresRegistry._version_id(conn, to_hash)
    moved = await conn.execute(
        sa.update(active_pointers)
        .where(
            active_pointers.c.experiment_id == experiment_id,
            active_pointers.c.agent_id == agent_id,
            active_pointers.c.version_id == from_id,
        )
        .values(version_id=to_id, updated_at=sa.func.now())
    )
    if moved.rowcount != 1:
        raise RegistryError(f"the active version of {experiment_id}/{agent_id} is no longer {from_hash}")


def _conforms(registry: PostgresRegistry) -> AgentRegistry:
    """Static check (mypy): PostgresRegistry implements the AgentRegistry protocol."""
    return registry
