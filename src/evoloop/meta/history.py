"""Reads what the meta-policy learns from: the cycle's failures and the improvement history (learner login).

Everything here comes from the ``core`` schema: train-split trajectories, their experiences, knowledge items, and the
``core.improvement_episodes`` view (choices, candidates and verified rewards). Nothing sealed is reachable.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.contracts.enums import (
    Attribution,
    CandidateStatus,
    ExperienceKind,
    FailureCategory,
    HypothesisStatus,
    MemoryStatus,
    MemoryType,
    RiskLevel,
    StrategyArm,
)
from evoloop.contracts.meta import FeatureSpec, LearningContext
from evoloop.db.tables import (
    candidates,
    cluster_members,
    core_trajectories,
    experience_clusters,
    experiences,
    improvement_episodes,
    memory_items,
)
from evoloop.meta.features import ArmHistory, CycleStats, FeatureError, build_context

RISK_VALUE = {RiskLevel.LOW: 0.0, RiskLevel.MEDIUM: 0.5, RiskLevel.HIGH: 1.0}


@dataclass(frozen=True)
class ImprovementEpisode:
    choice_id: str
    generation: int
    arm: StrategyArm
    candidate_ids: tuple[str, ...]
    promoted_candidate_id: str | None
    reward_id: str | None
    reward: float | None
    """None while the choice is open, or if none of its candidates was ever evaluated."""
    cost_usd: float | None


class ImprovementHistory:
    def __init__(self, engine: AsyncEngine) -> None:
        self.engine = engine

    async def episodes(self, experiment_id: str) -> list[ImprovementEpisode]:
        e = improvement_episodes.c
        async with self.engine.connect() as conn:
            rows = (
                await conn.execute(
                    sa.select(improvement_episodes).where(e.experiment_id == experiment_id).order_by(e.generation)
                )
            ).all()
        return [
            ImprovementEpisode(
                choice_id=str(r.choice_id),
                generation=r.generation,
                arm=StrategyArm(r.arm),
                candidate_ids=tuple(str(c) for c in r.candidate_ids),
                promoted_candidate_id=None if r.promoted_candidate_id is None else str(r.promoted_candidate_id),
                reward_id=r.reward_id,
                reward=r.reward,
                cost_usd=r.cost_usd,
            )
            for r in rows
        ]

    async def arms(self, experiment_id: str) -> dict[StrategyArm, ArmHistory]:
        rewards: dict[StrategyArm, list[float]] = defaultdict(list)
        costs: dict[StrategyArm, list[float]] = defaultdict(list)
        risks: dict[StrategyArm, list[float]] = defaultdict(list)
        for e in await self.episodes(experiment_id):
            if e.reward is not None and e.cost_usd is not None:
                rewards[e.arm].append(e.reward)
                costs[e.arm].append(e.cost_usd)
        stmt = (
            sa.select(candidates.c.strategy, candidates.c.risk_level, candidates.c.status)
            .where(candidates.c.scope == experiment_id, candidates.c.choice_id.is_not(None))
            .order_by(candidates.c.id)
        )
        async with self.engine.connect() as conn:
            for row in await conn.execute(stmt):
                invalid = row.status == CandidateStatus.INVALID.value
                risks[StrategyArm(row.strategy)].append(1.0 if invalid else RISK_VALUE[RiskLevel(row.risk_level)])
        return {a: ArmHistory(tuple(rewards[a]), tuple(costs[a]), tuple(risks[a])) for a in StrategyArm}

    async def cycle(self, trajectory_ids: Sequence[str], generation: int, *, scope: str | None = None) -> CycleStats:
        """Statistics of one train batch (finalized core trajectories, already analyzed and clustered)."""
        ids = sorted(set(trajectory_ids))
        t = core_trajectories.trajectories
        ev = core_trajectories.events
        async with self.engine.connect() as conn:
            tasks = {
                str(r.id): str(r.task_id)
                for r in await conn.execute(sa.select(t.c.id, t.c.task_id).where(t.c.id.in_(ids), t.c.finalized))
            }
            if not ids or set(tasks) != set(ids):
                raise FeatureError(f"{len(ids) - len(tasks)} of {len(ids)} batch trajectories are not finalized runs")
            path = ev.c.payload["path"].astext
            activity = {
                str(r.trajectory_id): (r.steps, r.files)
                for r in await conn.execute(
                    sa.select(
                        ev.c.trajectory_id,
                        sa.func.count().filter(ev.c.type == "tool_invoked").label("steps"),
                        sa.func.count(sa.distinct(path)).filter(ev.c.type == "file_modified").label("files"),
                    )
                    .where(ev.c.trajectory_id.in_(ids))
                    .group_by(ev.c.trajectory_id)
                )
            }
            failures = (
                await conn.execute(
                    sa.select(
                        experiences.c.trajectory_id, experiences.c.category, experience_clusters.c.id.label("cid")
                    )
                    .outerjoin(cluster_members, cluster_members.c.experience_id == experiences.c.id)
                    .outerjoin(
                        experience_clusters,
                        sa.and_(
                            experience_clusters.c.id == cluster_members.c.cluster_id,
                            experience_clusters.c.scope.is_not_distinct_from(scope),
                        ),
                    )
                    .where(
                        experiences.c.trajectory_id.in_(ids),
                        experiences.c.kind == ExperienceKind.FAILURE.value,
                        experiences.c.attribution == Attribution.MODEL.value,
                        experiences.c.status != HypothesisStatus.REFUTED.value,
                    )
                )
            ).all()
            by_category: dict[FailureCategory, set[str]] = defaultdict(set)
            for f in failures:
                by_category[FailureCategory(f.category)].add(str(f.trajectory_id))
            # most trajectories; ties go to the first category of the taxonomy
            dominant = max(FailureCategory, key=lambda c: len(by_category[c])) if failures else None
            clusters: dict[str, set[str]] = defaultdict(set)
            for f in failures:
                if dominant is not None and f.category == dominant.value and f.cid is not None:
                    clusters[str(f.cid)].add(tasks[str(f.trajectory_id)])
            knowledge = 0
            if dominant is not None:
                knowledge = (
                    await conn.execute(
                        sa.select(sa.func.count())
                        .select_from(memory_items)
                        .where(
                            memory_items.c.memory_type == MemoryType.SEMANTIC.value,
                            memory_items.c.status == MemoryStatus.ACTIVE.value,
                            memory_items.c.scope.is_not_distinct_from(scope),
                            memory_items.c.payload["applicability"]["categories"].contains([dominant.value]),
                        )
                    )
                ).scalar_one()
        return CycleStats(
            generation=generation,
            dominant_category=dominant,
            recurrence=max((len(m) for m in clusters.values()), default=0) / len(set(tasks.values())),
            median_steps=float(statistics.median(activity.get(i, (0, 0))[0] for i in ids)),
            median_files=float(statistics.median(activity.get(i, (0, 0))[1] for i in ids)),
            knowledge_items=knowledge,
        )

    async def context(
        self,
        spec: FeatureSpec,
        arms: tuple[StrategyArm, ...],
        experiment_id: str,
        trajectory_ids: Sequence[str],
        generation: int,
        *,
        scope: str | None = None,
    ) -> LearningContext:
        """The learning context of one generation. ``scope`` is the memory scope (default: the experiment)."""
        cycle = await self.cycle(trajectory_ids, generation, scope=scope or experiment_id)
        return build_context(spec, cycle, await self.arms(experiment_id), arms)
