"""Consolidation: from analyzed trajectories and recurring patterns to memory items (architecture.md section 4.5).

* :meth:`Consolidator.episodic` writes one episodic item per analyzed train or skill-trial trajectory: what was
  attempted, how it ended and what the deterministic analysis found. Provenance: the trajectory and every
  experience of it. The summary holds the train-split grade (passed or failed) and nothing about hidden tests.
* :meth:`Consolidator.semantic` turns each recurring pattern (a cluster spanning several tasks, see
  :meth:`ExperienceStore.patterns`) into a semantic knowledge item whose statement is the pattern's lesson.
  Provenance: the cluster (derived_from) and each member experience (supports), so :meth:`MemoryStore.trace` reaches
  every trajectory behind it. Consolidating the same pattern again only adds support (exact dedup).
* :meth:`Consolidator.procedural` records a validated skill as a procedural item (what the skill does and when to
  use it). Provenance: the skill (derived_from) and the with-skill trial runs (supports). Only validated skills are
  accepted, here and by the database.

Confidence of semantic knowledge grows with independent evidence and never reaches certainty:
``min(CAP, 1 - 1 / (1 + distinct tasks))``. It is still a hypothesis; only verified rewards (later milestones) can
promote it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from evoloop.analysis.analyzer import LEARNABLE
from evoloop.analysis.store import Pattern
from evoloop.contracts.enums import ExperienceKind, ProvenanceRelation, ProvenanceSource, SkillValidationStatus
from evoloop.contracts.experience import Experience
from evoloop.contracts.ids import new_id
from evoloop.contracts.memory import Applicability, EpisodicMemoryItem, ProceduralMemoryItem, SemanticKnowledgeItem
from evoloop.contracts.skill import ProvenanceRef, Skill, SkillTrial
from evoloop.contracts.trajectory import Trajectory
from evoloop.memory.store import AddResult, MemoryStore

CREATED_BY = "consolidator-v1"
CONFIDENCE_CAP = 0.9
EPISODIC_CONFIDENCE = 0.9
"""An episode is an observed fact (this happened); its confidence is about the record, not a lesson."""


class ConsolidationRefusedError(ValueError):
    pass


@dataclass(frozen=True)
class ConsolidationResult:
    created: tuple[str, ...]
    reinforced: tuple[str, ...]
    skipped: tuple[str, ...] = ()


def episode_summary(trajectory: Trajectory, graded: bool | None, experiences: Sequence[Experience]) -> str:
    grade = {True: "passed", False: "failed", None: "was not graded"}[graded]
    failures = sorted({str(e.category) for e in experiences if e.kind is ExperienceKind.FAILURE and e.category})
    lessons = sorted({e.lesson for e in experiences if e.lesson})
    parts = [f"Run of task {trajectory.task_id} ended {trajectory.outcome} and {grade}."]
    if failures:
        parts.append("Diagnosed: " + ", ".join(failures) + ".")
    if lessons:
        parts.append("Lessons: " + " ".join(lessons))
    return " ".join(parts)[:4_000]


def pattern_confidence(distinct_tasks: int) -> float:
    return round(min(CONFIDENCE_CAP, 1.0 - 1.0 / (1.0 + distinct_tasks)), 4)


class Consolidator:
    def __init__(
        self,
        store: MemoryStore,
        *,
        scope: str | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        id_factory: Callable[[], str] = new_id,
    ) -> None:
        self.store = store
        self.scope = scope
        self._clock = clock
        self._new_id = id_factory

    async def episodic(
        self, trajectory: Trajectory, experiences: Sequence[Experience], graded: bool | None = None
    ) -> AddResult:
        if trajectory.purpose not in LEARNABLE or trajectory.outcome is None:
            raise ConsolidationRefusedError("only finished train or skill-trial runs become episodic memory")
        if any(e.trajectory_id != trajectory.trajectory_id for e in experiences):
            raise ConsolidationRefusedError("experiences of another trajectory")
        provenance = [ProvenanceRef(source_type=ProvenanceSource.TRAJECTORY, source_id=trajectory.trajectory_id)]
        provenance += [
            ProvenanceRef(source_type=ProvenanceSource.EXPERIENCE, source_id=e.experience_id) for e in experiences
        ]
        item_id = self._new_id()
        item = EpisodicMemoryItem(
            item_id=item_id,
            lineage_id=item_id,
            version=1,
            confidence=EPISODIC_CONFIDENCE,
            provenance=tuple(provenance),
            created_by=CREATED_BY,
            valid_from=self._clock(),
            trajectory_id=trajectory.trajectory_id,
            task_id=trajectory.task_id,
            outcome=trajectory.outcome,
            passed=graded,
            summary=episode_summary(trajectory, graded, experiences),
        )
        return await self.store.add(item, self.scope)

    async def semantic(self, patterns: Sequence[Pattern]) -> ConsolidationResult:
        created: list[str] = []
        reinforced: list[str] = []
        skipped: list[str] = []
        for p in patterns:
            if p.lesson is None:
                skipped.append(p.cluster_id)
                continue
            provenance = [ProvenanceRef(source_type=ProvenanceSource.CLUSTER, source_id=p.cluster_id)]
            provenance += [
                ProvenanceRef(
                    source_type=ProvenanceSource.EXPERIENCE, source_id=e, relation=ProvenanceRelation.SUPPORTS
                )
                for e in p.experience_ids
            ]
            item_id = self._new_id()
            item = SemanticKnowledgeItem(
                item_id=item_id,
                lineage_id=item_id,
                version=1,
                confidence=pattern_confidence(len(p.task_ids)),
                provenance=tuple(provenance),
                created_by=CREATED_BY,
                valid_from=self._clock(),
                statement=p.lesson,
                applicability=Applicability(categories=(p.category,)),
            )
            result = await self.store.add(item, self.scope)
            (created if result.created else reinforced).append(result.item_id)
        return ConsolidationResult(tuple(created), tuple(reinforced), tuple(skipped))

    async def procedural(self, skill: Skill, trial: SkillTrial) -> AddResult:
        if skill.validation_status is not SkillValidationStatus.VALIDATED:
            raise ConsolidationRefusedError("only validated skills become procedural memory")
        if trial.skill_id != skill.skill_id or trial.decision is not SkillValidationStatus.VALIDATED:
            raise ConsolidationRefusedError("the trial does not validate this skill")
        provenance = [ProvenanceRef(source_type=ProvenanceSource.SKILL, source_id=skill.skill_id)]
        provenance += [
            ProvenanceRef(
                source_type=ProvenanceSource.TRAJECTORY,
                source_id=p.with_trajectory_id,
                relation=ProvenanceRelation.SUPPORTS,
            )
            for p in trial.pairs
        ]
        item_id = self._new_id()
        item = ProceduralMemoryItem(
            item_id=item_id,
            lineage_id=item_id,
            version=1,
            confidence=pattern_confidence(len({p.task_id for p in trial.pairs})),
            provenance=tuple(provenance),
            created_by=CREATED_BY,
            valid_from=self._clock(),
            skill=skill,
        )
        return await self.store.add(item, self.scope)
