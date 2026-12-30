"""A study: several experiments planned, frozen and analysed together (M8, ADR-027).

:class:`StudyPlan` is the pre-registration. It is written and committed before any run and fixes which configurations
run (by content hash), on which split, with which learning settings, which contrasts are primary, and how they are
tested. The experiment manager refuses a configuration, split or setting that the plan does not name.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from evoloop.contracts.base import Contract
from evoloop.contracts.evaluation import TaskEvaluation
from evoloop.contracts.ids import ContentHash, Identifier, NonNegFloat, NonNegInt


class EnvironmentManifest(Contract):
    """What else a result depends on. Every experiment of a study must run in the same environment."""

    code_commit: str
    code_dirty: bool
    lock_hash: ContentHash
    """sha256 of ``uv.lock``."""
    benchmark_lock_hash: ContentHash
    """sha256 of the sealed-bundle lock (hidden tests and references, by hash only)."""
    agent_image_id: str
    grader_image_id: str
    model_ids: dict[Identifier, str]
    """Workload to requested model id; the ids the provider reported are in the trajectories."""
    pricing_versions: tuple[str, ...]
    embedder: str
    python: str
    platform: str


class PlannedRun(Contract):
    """One learning run (a configuration with its seed)."""

    name: Identifier
    arm: Identifier
    """The label it is analysed under: B0 to B4, or an ablation such as A1."""
    seed: int
    config_hash: ContentHash


class Contrast(Contract):
    contrast_id: Identifier
    treatment: Identifier
    control: Identifier

    @model_validator(mode="after")
    def _different(self) -> Self:
        if self.treatment == self.control:
            raise ValueError("a contrast compares two different arms")
        return self


class AnalysisPlan(Contract):
    """Fixed before any result is seen (methodology section 7)."""

    ci_level: Annotated[float, Field(gt=0.5, lt=1.0)] = 0.95
    alpha: Annotated[float, Field(gt=0.0, lt=0.5)] = 0.05
    resamples: Annotated[int, Field(ge=1_000)] = 10_000
    permutations: Annotated[int, Field(ge=1_000)] = 10_000
    seed: int = 20260101


class StudyPlan(Contract):
    schema_version: Literal["study/1"] = "study/1"
    name: Identifier
    kind: Literal["confirmatory", "pilot"]
    """A pilot (scripted agents, calibration) is never reported as evidence for a hypothesis."""
    split_digest: ContentHash
    settings_digest: ContentHash
    runs: tuple[PlannedRun, ...] = Field(min_length=1)
    primary: tuple[Contrast, ...] = ()
    """Tested together under Holm-Bonferroni."""
    exploratory: tuple[Contrast, ...] = ()
    analysis: AnalysisPlan = AnalysisPlan()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if len({r.name for r in self.runs}) != len(self.runs):
            raise ValueError("run names must be unique")
        if len({(r.arm, r.seed) for r in self.runs}) != len(self.runs):
            raise ValueError("an arm has at most one run per seed")
        contrasts = (*self.primary, *self.exploratory)
        if len({c.contrast_id for c in contrasts}) != len(contrasts):
            raise ValueError("contrast ids must be unique")
        unknown = {a for c in contrasts for a in (c.treatment, c.control)} - {r.arm for r in self.runs}
        if unknown:
            raise ValueError(f"contrasts name arms without runs: {sorted(unknown)}")
        return self


class CheckpointResult(Contract):
    """The test split at one checkpoint. Sealed: the learner never sees it."""

    result_id: Identifier
    experiment_id: Identifier
    generation: NonNegInt
    agent_version_hash: ContentHash
    memory_snapshot_id: Identifier | None = None
    skill_snapshot_id: Identifier | None = None
    learning_usd: NonNegFloat
    """Learning cost so far, from the spend ledger (test runs are measurement, not learning)."""
    test_usd: NonNegFloat
    reused_from: NonNegInt | None = None
    """Generation whose runs this repeats: the agent, its memory and its skills had not changed since."""
    evaluations: tuple[TaskEvaluation, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if self.reused_from is not None and self.reused_from >= self.generation:
            raise ValueError("a checkpoint can only reuse an earlier one")
        if len({(e.task_id, e.repeat_idx) for e in self.evaluations}) != len(self.evaluations):
            raise ValueError("one evaluation per task and repeat")
        return self


__all__ = [
    "AnalysisPlan",
    "CheckpointResult",
    "Contrast",
    "EnvironmentManifest",
    "PlannedRun",
    "StudyPlan",
]
