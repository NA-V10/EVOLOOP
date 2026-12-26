"""The experience analyzer: deterministic extractors, the attribution gate and an optional LLM classifier.

Only finished ``train`` and ``skill_trial`` trajectories are analyzed. Pilot runs are never learned from (ADR-017),
and sealed runs are out of the learning plane's reach (the database enforces both too).
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass, field

from evoloop.analysis.attribution import attribute, attribution_for
from evoloop.analysis.classifier import ClassifierOutcome, LlmClassifier
from evoloop.analysis.extractors import Finding, extract
from evoloop.contracts.enums import AnalyzerSource, Attribution, RunPurpose
from evoloop.contracts.experience import EvidenceRef, Experience
from evoloop.contracts.ids import new_id
from evoloop.contracts.protocols import ArtifactStore
from evoloop.contracts.trajectory import Trajectory

LEARNABLE = frozenset({RunPurpose.TRAIN, RunPurpose.SKILL_TRIAL})


class AnalysisRefusedError(ValueError):
    pass


@dataclass(frozen=True)
class Diagnosis:
    experience: Experience
    signal: str | None
    """The deterministic extractor that produced it; None for the LLM classifier."""
    model_config_hash: str | None = None


@dataclass(frozen=True)
class AnalysisReport:
    trajectory_id: str
    attribution: Attribution
    findings: tuple[Finding, ...]
    diagnoses: tuple[Diagnosis, ...]
    classifier: ClassifierOutcome | None = None
    notes: tuple[str, ...] = field(default=())

    @property
    def experiences(self) -> tuple[Experience, ...]:
        return tuple(d.experience for d in self.diagnoses)


class Analyzer:
    def __init__(
        self,
        *,
        classifier: LlmClassifier | None = None,
        artifacts: ArtifactStore | None = None,
        id_factory: Callable[[], str] = new_id,
    ) -> None:
        self.classifier = classifier
        self.artifacts = artifacts
        self._new_id = id_factory

    async def analyze(
        self, trajectory: Trajectory, graded: bool | None = None, task_tags: Collection[str] = ()
    ) -> tuple[Experience, ...]:
        return (await self.report(trajectory, graded, task_tags)).experiences

    async def report(
        self, trajectory: Trajectory, graded: bool | None = None, task_tags: Collection[str] = ()
    ) -> AnalysisReport:
        if trajectory.purpose not in LEARNABLE:
            raise AnalysisRefusedError(f"{trajectory.purpose} trajectories are never analyzed for learning")
        if trajectory.outcome is None:
            raise AnalysisRefusedError("only finished trajectories are analyzed")
        findings = extract(trajectory, graded, self.artifacts)
        gate = attribute(findings, task_tags)
        diagnoses = [Diagnosis(self._experience(trajectory, f, gate), f.signal) for f in findings]
        outcome = None
        if self.classifier is not None:
            outcome = await self.classifier.classify(trajectory, graded, findings, gate)
            if outcome.experience is not None:
                diagnoses.append(Diagnosis(outcome.experience, None, self.classifier.config.content_hash()))
        return AnalysisReport(trajectory.trajectory_id, gate, tuple(findings), tuple(diagnoses), outcome)

    def _experience(self, t: Trajectory, f: Finding, gate: Attribution) -> Experience:
        spec = f.spec
        hypothesis = spec.hypothesis + (f" ({f.note})" if f.note else "")
        return Experience(
            experience_id=self._new_id(),
            trajectory_id=t.trajectory_id,
            kind=spec.kind,
            category=spec.category,
            attribution=attribution_for(f, gate),
            evidence=tuple(EvidenceRef(trajectory_id=t.trajectory_id, seq=s, note=f.signal) for s in f.seqs),
            root_cause_hypothesis=hypothesis[:2000],
            confidence=spec.confidence,
            lesson=spec.lesson,
            analyzer=AnalyzerSource.DETERMINISTIC,
        )
