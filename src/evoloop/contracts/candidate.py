"""Improvement candidates produced by the evolution engine (spec section 9)."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, StringConstraints

from evoloop.contracts.base import Contract
from evoloop.contracts.enums import ApprovalState, CandidateStatus, FailureCategory, RiskLevel, StrategyArm
from evoloop.contracts.ids import ContentHash, Identifier, NonNegFloat, PosInt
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
    regression_risks: tuple[Text, ...] = ()
    evaluation_plan: EvaluationPlan = EvaluationPlan()
    risk_level: RiskLevel
    approval_state: ApprovalState = ApprovalState.NOT_REQUIRED
    status: CandidateStatus = CandidateStatus.PROPOSED
