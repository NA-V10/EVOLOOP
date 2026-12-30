"""Improvement candidates produced by the evolution engine (spec section 9, ADR-024).

A candidate is a parent version plus a typed HarnessPatch. ``risk_level`` is always the deterministic classifier's
verdict (``evolution.patching.classify_risk``), never the generator's claim. A candidate whose patch cannot be applied
is kept in the archive with ``status=invalid``, no child version and the reason.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, model_validator

from evoloop.contracts.base import Contract
from evoloop.contracts.enums import ApprovalState, CandidateStatus, FailureCategory, RiskLevel, StrategyArm
from evoloop.contracts.ids import ContentHash, GitSha, Identifier, NonNegFloat, PosInt
from evoloop.contracts.patch import HarnessPatch

Text = Annotated[str, StringConstraints(min_length=1, max_length=4_000)]


class EvaluationPlan(Contract):
    split: Literal["selection"] = "selection"
    """Candidates are only ever evaluated on the selection split; test is sealed for reporting."""
    screen_tasks: PosInt = 20
    confirm_repeats: PosInt = 2


class Candidate(Contract):
    candidate_id: Identifier
    choice_id: Identifier | None = None
    parent_version_hash: ContentHash
    child_version_hash: ContentHash | None = None
    strategy: StrategyArm
    patch: HarnessPatch
    modification_description: Text
    target_failure_category: FailureCategory
    supporting_experience_ids: tuple[Identifier, ...] = Field(min_length=1)
    expected_benefit: Text
    """Generator's prediction. Recorded for analysis only: never used for promotion or reward."""
    expected_cost_usd: NonNegFloat
    """Also the generator's prediction; the measured cost is ``generation_cost_usd``."""
    generation_cost_usd: NonNegFloat | None = None
    """Measured cost of producing this candidate; required when it was made for a strategy choice."""
    regression_risks: tuple[Text, ...] = ()
    evaluation_plan: EvaluationPlan = EvaluationPlan()
    risk_level: RiskLevel
    approval_state: ApprovalState = ApprovalState.NOT_REQUIRED
    status: CandidateStatus = CandidateStatus.PROPOSED
    invalid_reason: Text | None = None
    git_commit: GitSha | None = None
    """Commit of the child bundle on the candidate's branch in the harness store."""

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        invalid = self.status is CandidateStatus.INVALID
        if invalid != (self.invalid_reason is not None):
            raise ValueError("an invalid candidate needs a reason, and only an invalid one has one")
        if invalid and (self.child_version_hash is not None or self.git_commit is not None):
            raise ValueError("an invalid candidate has no child version")
        if invalid and self.approval_state is not ApprovalState.NOT_REQUIRED:
            raise ValueError("an invalid candidate is never sent for approval")
        if self.child_version_hash == self.parent_version_hash:
            raise ValueError("a candidate's child differs from its parent")
        pending = self.approval_state is ApprovalState.PENDING
        if pending != (self.status is CandidateStatus.AWAITING_APPROVAL):
            raise ValueError("awaiting_approval is exactly the pending approval state")
        if self.risk_level is not RiskLevel.HIGH and self.approval_state is not ApprovalState.NOT_REQUIRED:
            raise ValueError("only high-risk candidates go through approval")
        if self.risk_level is RiskLevel.HIGH and not invalid and self.approval_state is ApprovalState.NOT_REQUIRED:
            raise ValueError("a valid high-risk candidate needs human approval")
        return self
