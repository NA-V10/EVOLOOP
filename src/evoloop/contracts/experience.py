"""Diagnosed experiences (spec section 6). Every diagnosis is a hypothesis with cited evidence."""

from __future__ import annotations

from typing import Annotated, Self

from pydantic import Field, StringConstraints, model_validator

from evoloop.contracts.base import Contract
from evoloop.contracts.enums import (
    AnalyzerSource,
    Attribution,
    ExperienceKind,
    FailureCategory,
    HypothesisStatus,
)
from evoloop.contracts.ids import Identifier, NonNegInt, Probability

Text = Annotated[str, StringConstraints(min_length=1, max_length=2_000)]


class EvidenceRef(Contract):
    trajectory_id: Identifier
    seq: NonNegInt
    note: Annotated[str, StringConstraints(max_length=500)] = ""


class Experience(Contract):
    experience_id: Identifier
    trajectory_id: Identifier
    kind: ExperienceKind
    category: FailureCategory | None
    attribution: Attribution
    evidence: tuple[EvidenceRef, ...] = Field(min_length=1)
    root_cause_hypothesis: Text
    alternatives: tuple[Text, ...] = ()
    confidence: Probability
    lesson: Text | None = None
    status: HypothesisStatus = HypothesisStatus.HYPOTHESIS
    analyzer: AnalyzerSource
    cluster_id: Identifier | None = None

    @model_validator(mode="after")
    def _rules(self) -> Self:
        if self.kind is ExperienceKind.FAILURE and self.category is None:
            raise ValueError("a failure experience needs a category")
        if self.kind is ExperienceKind.SUCCESS and self.category is not None:
            raise ValueError("a success experience has no failure category")
        if any(e.trajectory_id != self.trajectory_id for e in self.evidence):
            raise ValueError("evidence must cite events of the diagnosed trajectory")
        return self
