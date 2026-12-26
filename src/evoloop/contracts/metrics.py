"""Inputs and outputs of the research metrics (methodology section 5)."""

from __future__ import annotations

from typing import Annotated, Self

from pydantic import Field, StringConstraints, model_validator

from evoloop.contracts.base import Contract
from evoloop.contracts.enums import Attribution, FailureCategory
from evoloop.contracts.ids import Identifier, NonNegFloat, NonNegInt


class TaskOutcome(Contract):
    """One graded (task, repeat). Environment-attributed outcomes are excluded from success rates."""

    task_id: Identifier
    repeat_idx: NonNegInt = 0
    passed: bool
    attribution: Attribution = Attribution.MODEL


class FailureObservation(Contract):
    failure_id: Identifier
    category: FailureCategory
    cluster_id: Identifier | None = None
    targeted_lesson_active: bool
    """True if a lesson/skill targeting this category was active and this failure falls in a cluster seen before
    that lesson became active, i.e. the failure *recurred* despite the system having learned about it."""


class SkillRetrievalObservation(Contract):
    trajectory_id: Identifier
    skill_id: Identifier
    invoked: bool
    run_passed: bool


class MetricValue(Contract):
    """A metric value, or ``None`` with an explicit reason (never a silent 0)."""

    name: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    value: float | None
    n: NonNegInt
    reason: str | None = None

    @model_validator(mode="after")
    def _value_or_reason(self) -> Self:
        if (self.value is None) == (self.reason is None):
            raise ValueError("exactly one of value and reason must be set")
        return self


class MetricsSnapshot(Contract):
    experiment_id: Identifier
    checkpoint_generation: NonNegInt
    cumulative_cost_usd: NonNegFloat
    values: tuple[MetricValue, ...] = Field(min_length=1)
