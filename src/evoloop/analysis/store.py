"""Experience persistence, clustering and pattern detection (architecture.md section 4.4, steps 4-5).

* :meth:`ExperienceStore.record` stores the diagnoses of one analysis report. The database refuses experiences of
  pilot, sealed or unfinalized runs; a trajectory is recorded once (re-analysis would double-count its findings).
* :meth:`ExperienceStore.cluster` groups model-attributed failures and inefficiencies by leader clustering: within
  one category, an experience joins the most similar cluster whose centroid (the founding experience's embedding)
  it matches at or above ``threshold``, or founds a new one. Memberships are immutable; clustering is incremental
  and deterministic (experiences in creation order).
* :meth:`ExperienceStore.patterns` reports clusters that recur: at least ``min_members`` experiences from at least
  ``min_tasks`` distinct tasks. Only patterns become semantic knowledge (one bad run is an anecdote, not a lesson).

Environment-attributed and ambiguous-task experiences are stored (for statistics) but never clustered into model
lessons: an environment fault must not teach the agent anything about its own behaviour.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.analysis.analyzer import AnalysisReport
from evoloop.contracts.enums import Attribution, ExperienceKind, FailureCategory, HypothesisStatus
from evoloop.contracts.experience import Experience
from evoloop.contracts.ids import new_id
from evoloop.contracts.model import ModelConfig
from evoloop.db.tables import cluster_members, core_trajectories, experience_clusters, experiences
from evoloop.memory.embedding import Embedder, cosine
from evoloop.registry.store import PostgresRegistry

CLUSTER_THRESHOLD = 0.8
trajectories = core_trajectories.trajectories


class AlreadyAnalyzedError(ValueError):
    pass


@dataclass(frozen=True)
class StoredExperience:
    experience: Experience
    signal: str | None
    task_id: str
    cluster_id: str | None


@dataclass(frozen=True)
class ClusteringResult:
    assigned: int
    new_clusters: tuple[str, ...]


@dataclass(frozen=True)
class Pattern:
    cluster_id: str
    category: FailureCategory
    experience_ids: tuple[str, ...]
    trajectory_ids: tuple[str, ...]
    task_ids: tuple[str, ...]
    lesson: str | None
    """The most frequent lesson among the members (ties broken alphabetically); None if no member has one."""


@dataclass(frozen=True)
class FailureStat:
    """Failures and inefficiencies (everything but successes) by category and attribution."""

    category: FailureCategory | None
    attribution: Attribution
    count: int


def cluster_text(e: Experience) -> str:
    return " ".join(x for x in (str(e.category or ""), e.root_cause_hypothesis, e.lesson or "") if x)


class ExperienceStore:
    def __init__(self, engine: AsyncEngine) -> None:
        self.engine = engine

    async def record(self, report: AnalysisReport, analyzer_config: ModelConfig | None = None) -> int:
        """Store the report's experiences. ``analyzer_config`` is required when the LLM classifier contributed."""
        hashes = {d.model_config_hash for d in report.diagnoses if d.model_config_hash is not None}
        if hashes and (analyzer_config is None or {analyzer_config.content_hash()} != hashes):
            raise ValueError("pass the analyzer model config that produced the LLM diagnosis")
        async with self.engine.begin() as conn:
            exists = await conn.execute(
                sa.select(experiences.c.id).where(experiences.c.trajectory_id == report.trajectory_id).limit(1)
            )
            if exists.first() is not None:
                raise AlreadyAnalyzedError(f"trajectory {report.trajectory_id} is already analyzed")
            if analyzer_config is not None and hashes:
                await PostgresRegistry(self.engine).register_model_config(analyzer_config, conn)
            if report.diagnoses:
                await conn.execute(
                    insert(experiences).values(
                        [
                            {
                                "id": d.experience.experience_id,
                                "trajectory_id": d.experience.trajectory_id,
                                "kind": d.experience.kind.value,
                                "category": None if d.experience.category is None else d.experience.category.value,
                                "attribution": d.experience.attribution.value,
                                "signal": d.signal,
                                "analyzer": d.experience.analyzer.value,
                                "analyzer_model_config_hash": d.model_config_hash,
                                "confidence": d.experience.confidence,
                                "status": d.experience.status.value,
                                "payload": d.experience.model_dump(mode="json"),
                            }
                            for d in report.diagnoses
                        ]
                    )
                )
        return len(report.diagnoses)

    async def analyzed(self, trajectory_ids: Sequence[str]) -> set[str]:
        """Which of these trajectories already have recorded experiences."""
        if not trajectory_ids:
            return set()
        async with self.engine.connect() as conn:
            rows = await conn.execute(
                sa.select(experiences.c.trajectory_id).where(experiences.c.trajectory_id.in_(trajectory_ids)).distinct()
            )
            return {str(t) for (t,) in rows}

    async def find(
        self,
        *,
        trajectory_id: str | None = None,
        category: FailureCategory | None = None,
        attribution: Attribution | None = None,
        limit: int = 500,
    ) -> list[StoredExperience]:
        stmt = (
            sa.select(
                experiences.c.payload,
                experiences.c.status,
                experiences.c.signal,
                trajectories.c.task_id,
                cluster_members.c.cluster_id,
            )
            .join(trajectories, trajectories.c.id == experiences.c.trajectory_id)
            .outerjoin(cluster_members, cluster_members.c.experience_id == experiences.c.id)
            .order_by(experiences.c.created_at, experiences.c.id)
            .limit(limit)
        )
        if trajectory_id is not None:
            stmt = stmt.where(experiences.c.trajectory_id == trajectory_id)
        if category is not None:
            stmt = stmt.where(experiences.c.category == category.value)
        if attribution is not None:
            stmt = stmt.where(experiences.c.attribution == attribution.value)
        async with self.engine.connect() as conn:
            rows = (await conn.execute(stmt)).all()
        out = []
        for r in rows:
            cluster = None if r.cluster_id is None else str(r.cluster_id)
            payload = dict(r.payload) | {"status": r.status, "cluster_id": cluster}
            out.append(StoredExperience(Experience.model_validate(payload), r.signal, str(r.task_id), cluster))
        return out

    async def set_status(self, experience_id: str, status: HypothesisStatus) -> None:
        """Mark a hypothesis supported or refuted (the database allows this to the evaluation role only)."""
        async with self.engine.begin() as conn:
            await conn.execute(
                sa.update(experiences).where(experiences.c.id == experience_id).values(status=status.value)
            )

    async def cluster(
        self, embedder: Embedder, threshold: float = CLUSTER_THRESHOLD, scope: str | None = None
    ) -> ClusteringResult:
        """Cluster the pending experiences of ``scope`` (the experiment id: experiences of runs with that
        ``experiment_id``) against that scope's clusters only."""
        async with self.engine.begin() as conn:
            pending = (
                await conn.execute(
                    sa.select(experiences.c.id, experiences.c.payload)
                    .outerjoin(cluster_members, cluster_members.c.experience_id == experiences.c.id)
                    .join(trajectories, trajectories.c.id == experiences.c.trajectory_id)
                    .where(
                        trajectories.c.experiment_id.is_not_distinct_from(scope),
                        cluster_members.c.experience_id.is_(None),
                        experiences.c.kind != ExperienceKind.SUCCESS.value,
                        experiences.c.category.is_not(None),
                        experiences.c.attribution == Attribution.MODEL.value,
                        experiences.c.status != HypothesisStatus.REFUTED.value,
                    )
                    .order_by(experiences.c.created_at, experiences.c.id)
                )
            ).all()
            if not pending:
                return ClusteringResult(0, ())
            found = await conn.execute(
                sa.select(experience_clusters.c.id, experience_clusters.c.category, experience_clusters.c.centroid)
                .where(
                    experience_clusters.c.embedder == embedder.embedder_id,
                    experience_clusters.c.scope.is_not_distinct_from(scope),
                )
                .order_by(experience_clusters.c.created_at, experience_clusters.c.id)
            )
            leaders: dict[str, list[tuple[str, list[float]]]] = {}
            for cid, cat, centroid in found:
                leaders.setdefault(cat, []).append((str(cid), list(centroid)))
            exps = [Experience.model_validate(r.payload) for r in pending]
            vectors = embedder.embed([cluster_text(e) for e in exps])
            created: list[str] = []
            members = []
            for e, v in zip(exps, vectors, strict=True):
                category = str(e.category)
                scored = [(cosine(v, c), cid) for cid, c in leaders.get(category, [])]
                best = max(scored, key=lambda s: (s[0], s[1]), default=None)
                if best is not None and best[0] >= threshold:
                    similarity, cluster_id = best
                else:
                    cluster_id, similarity = new_id(), 1.0
                    await conn.execute(
                        insert(experience_clusters).values(
                            id=cluster_id, category=category, embedder=embedder.embedder_id, centroid=v, scope=scope
                        )
                    )
                    leaders.setdefault(category, []).append((cluster_id, v))
                    created.append(cluster_id)
                members.append(
                    {"experience_id": e.experience_id, "cluster_id": cluster_id, "similarity": min(1.0, similarity)}
                )
            await conn.execute(insert(cluster_members).values(members))
        return ClusteringResult(len(members), tuple(created))

    async def patterns(self, min_members: int = 3, min_tasks: int = 2, scope: str | None = None) -> list[Pattern]:
        stmt = (
            sa.select(
                cluster_members.c.cluster_id,
                experience_clusters.c.category,
                experiences.c.id,
                experiences.c.trajectory_id,
                experiences.c.payload,
                trajectories.c.task_id,
            )
            .join(experience_clusters, experience_clusters.c.id == cluster_members.c.cluster_id)
            .join(experiences, experiences.c.id == cluster_members.c.experience_id)
            .join(trajectories, trajectories.c.id == experiences.c.trajectory_id)
            .where(
                experiences.c.status != HypothesisStatus.REFUTED.value,
                experience_clusters.c.scope.is_not_distinct_from(scope),
            )
            .order_by(cluster_members.c.cluster_id, experiences.c.created_at, experiences.c.id)
        )
        async with self.engine.connect() as conn:
            rows = (await conn.execute(stmt)).all()
        groups: dict[str, list[Any]] = {}
        for r in rows:
            groups.setdefault(str(r.cluster_id), []).append(r)
        out = []
        for cid, members in groups.items():
            tasks = tuple(sorted({str(m.task_id) for m in members}))
            if len(members) < min_members or len(tasks) < min_tasks:
                continue
            lessons = Counter(str(m.payload["lesson"]) for m in members if m.payload.get("lesson"))
            lesson = min(lessons.items(), key=lambda kv: (-kv[1], kv[0]))[0] if lessons else None
            out.append(
                Pattern(
                    cluster_id=cid,
                    category=FailureCategory(str(members[0].category)),
                    experience_ids=tuple(str(m.id) for m in members),
                    trajectory_ids=tuple(sorted({str(m.trajectory_id) for m in members})),
                    task_ids=tasks,
                    lesson=lesson,
                )
            )
        return out

    async def failure_stats(self) -> list[FailureStat]:
        stmt = (
            sa.select(experiences.c.category, experiences.c.attribution, sa.func.count())
            .where(experiences.c.kind != ExperienceKind.SUCCESS.value)
            .group_by(experiences.c.category, experiences.c.attribution)
            .order_by(experiences.c.attribution, experiences.c.category)
        )
        async with self.engine.connect() as conn:
            rows = (await conn.execute(stmt)).all()
        return [FailureStat(None if c is None else FailureCategory(c), Attribution(a), int(n)) for c, a, n in rows]
