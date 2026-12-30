"""Evaluation-plane contracts.

``VerifiedReward`` can only be validated with the issuer token registered by ``evoloop.evaluation.reward``
(M0-T7). Direct construction, ``model_validate`` and ``model_validate_json`` without that token all fail, so a
reward cannot be fabricated from a predicted improvement. ``model_construct`` bypasses validation by design of
Pydantic; an architecture test forbids its use on this class outside the evaluation package.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Self

from pydantic import Field, ValidationInfo, model_validator

from evoloop.contracts.base import Contract
from evoloop.contracts.enums import Attribution, Decision, EvalStage, PromotionKind, RunOutcome, Split
from evoloop.contracts.ids import (
    ArtifactRef,
    ContentHash,
    Identifier,
    NonNegFloat,
    NonNegInt,
    PosInt,
    Probability,
)
from evoloop.contracts.task import ExecutionLimits
from evoloop.contracts.tools import TestSummary

UnitInterval = Annotated[float, Field(ge=-1.0, le=1.0)]


class EvaluationRequest(Contract):
    request_id: Identifier
    candidate_id: Identifier | None = None
    parent_version_hash: ContentHash
    child_version_hash: ContentHash
    split: Literal[Split.SELECTION, Split.TEST]
    stage: EvalStage
    task_ids: tuple[Identifier, ...] = Field(min_length=1)
    seeds: tuple[int, ...] = Field(min_length=1)
    repeats: PosInt = 1
    limits: ExecutionLimits


class StaticAnalysis(Contract):
    ruff_violations: NonNegInt | None = None
    """Ruff findings in the Python files the patch changed; None when ruff was not run."""
    mypy_errors: NonNegInt | None = None
    """None when the task repository is not type-checked."""


class SecurityFindings(Contract):
    bandit_high: NonNegInt = 0
    bandit_medium: NonNegInt = 0
    bandit_ran: bool = False
    """Whether the security scan ran. False means the bandit counts are unknown, not zero."""
    policy_violations: NonNegInt = 0
    """Command-policy violations found in the trajectory audit."""

    @model_validator(mode="after")
    def _unscanned_is_empty(self) -> Self:
        if not self.bandit_ran and (self.bandit_high or self.bandit_medium):
            raise ValueError("bandit findings without a bandit run")
        return self

    @property
    def violation(self) -> bool:
        return self.bandit_high > 0 or self.policy_violations > 0


class TaskEvaluation(Contract):
    """Structured grading evidence for one (task, repeat). Stored in the sealed schema."""

    evaluation_id: Identifier
    benchmark_run_id: Identifier
    task_id: Identifier
    repeat_idx: NonNegInt
    trajectory_id: Identifier
    outcome: RunOutcome
    attribution: Attribution
    passed: bool
    hidden_tests: TestSummary
    regression_tests: TestSummary
    static_analysis: StaticAnalysis = StaticAnalysis()
    security: SecurityFindings = SecurityFindings()
    evidence_ref: ArtifactRef | None = None

    @model_validator(mode="after")
    def _success_definition(self) -> Self:
        should_pass = (
            self.outcome is RunOutcome.FINISHED
            and self.hidden_tests.all_passed
            and self.regression_tests.failed == 0
            and self.regression_tests.errors == 0
            and not self.security.violation
        )
        if self.passed != should_pass:
            raise ValueError("'passed' must equal the methodology success definition (section 5)")
        return self


class EvaluationComparison(Contract):
    """Paired parent-vs-child comparison on identical tasks, seeds and limits."""

    comparison_id: Identifier
    candidate_id: Identifier
    stage: EvalStage
    split: Literal[Split.SELECTION, Split.TEST]
    parent_run_id: Identifier
    child_run_id: Identifier
    n_tasks: PosInt
    parent_success: Probability
    child_success: Probability
    paired_diff: UnitInterval
    ci_low: UnitInterval
    ci_high: UnitInterval
    ci_level: Probability
    regression_rate: Probability
    safety_violations: NonNegInt
    cost_usd: NonNegFloat
    decision: Decision
    rule_hash: ContentHash

    @model_validator(mode="after")
    def _ci(self) -> Self:
        if not self.ci_low <= self.paired_diff <= self.ci_high:
            raise ValueError("paired_diff must lie within its confidence interval")
        if abs((self.child_success - self.parent_success) - self.paired_diff) > 1e-9:
            raise ValueError("paired_diff must equal child_success - parent_success")
        return self


class Promotion(Contract):
    """One promotion-gate record (ADR-025): a promotion or rejection of a candidate, a rollback, or the initial
    pointer of an (experiment, agent). Written only by the evaluation plane or a human operator."""

    promotion_id: Identifier
    kind: PromotionKind
    experiment_id: Identifier
    agent_id: Identifier
    candidate_id: Identifier | None = None
    from_version_hash: ContentHash | None = None
    to_version_hash: ContentHash
    comparison_ids: tuple[Identifier, ...] = ()
    rule_hash: ContentHash | None = None
    reason: Annotated[str, Field(min_length=1, max_length=4000)]

    @model_validator(mode="after")
    def _shape(self) -> Self:
        decided = self.kind in (PromotionKind.PROMOTE, PromotionKind.REJECT)
        if decided != (self.candidate_id is not None) or decided != bool(self.comparison_ids):
            raise ValueError("promote and reject name a candidate and its comparisons; nothing else does")
        if decided != (self.rule_hash is not None):
            raise ValueError("promote and reject carry the hash of the rule that decided them")
        if (self.kind is PromotionKind.INITIALIZE) != (self.from_version_hash is None):
            raise ValueError("only the initial pointer has no previous version")
        if self.from_version_hash == self.to_version_hash:
            raise ValueError("a promotion record must change the version")
        return self


class RewardComponents(Contract):
    delta_p: UnitInterval
    cost_term: float
    regression_term: float
    safety_term: float
    raw: float
    clipped: UnitInterval


# --- issuer guard ---------------------------------------------------------------------------------------------
_REWARD_ISSUER: list[object] = []


def _register_reward_issuer(token: object) -> None:
    """Called exactly once, by evoloop.evaluation.reward at import time."""
    if _REWARD_ISSUER:
        raise RuntimeError("a VerifiedReward issuer is already registered")
    _REWARD_ISSUER.append(token)


class VerifiedReward(Contract):
    reward_id: Identifier
    choice_id: Identifier
    comparison_ids: tuple[Identifier, ...] = Field(min_length=1)
    reward: UnitInterval
    components: RewardComponents
    cost_usd: NonNegFloat
    """Measured generation plus evaluation cost of all of the choice's candidates."""
    issuer: Literal["evaluation"] = "evaluation"

    @model_validator(mode="before")
    @classmethod
    def _require_issuer(cls, data: Any, info: ValidationInfo) -> Any:
        context = info.context if isinstance(info.context, dict) else {}
        if not _REWARD_ISSUER or context.get("reward_issuer") is not _REWARD_ISSUER[0]:
            raise ValueError("VerifiedReward can only be issued by evoloop.evaluation from evaluation records")
        return data

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.reward != self.components.clipped:
            raise ValueError("reward must equal components.clipped")
        return self
