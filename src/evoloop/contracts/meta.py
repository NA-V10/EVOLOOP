"""REPO meta-learning contracts: features, learning context, strategy choices, policy state and policy versions."""

from __future__ import annotations

import math
from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, model_validator

from evoloop.contracts.base import Contract
from evoloop.contracts.enums import FailureCategory, PolicyChangeKind, StrategyArm
from evoloop.contracts.experiment import SelectorConfig
from evoloop.contracts.ids import ContentHash, Identifier, NonNegInt, PosInt, Probability

PositiveFloat = Annotated[float, Field(gt=0.0)]


class FeatureSpec(Contract):
    """How a learning context becomes numbers (methodology section 6.2). Frozen per experiment, inside the policy
    state: fixed scales, not statistics of the data, so a feature means the same thing in every generation."""

    name: Identifier = "repo-v1"
    categories: tuple[FailureCategory, ...] = (
        FailureCategory.PLANNING,
        FailureCategory.INCORRECT_MODIFICATION,
        FailureCategory.TOOL_SELECTION,
        FailureCategory.INEFFICIENT_WORKFLOW,
    )
    """One-hot categories; any other dominant category, or none, is ``category.other``."""
    steps_scale: PositiveFloat = 40.0
    files_scale: PositiveFloat = 5.0
    knowledge_scale: PositiveFloat = 20.0
    generation_scale: PositiveFloat = 20.0
    cost_scale_usd: PositiveFloat = 1.0
    prior_count: PositiveFloat = 2.0
    """Pseudo-observations that shrink an arm's history towards the prior (reward 0, risk 0.5)."""

    @model_validator(mode="after")
    def _categories(self) -> Self:
        if not self.categories or len(set(self.categories)) != len(self.categories):
            raise ValueError("categories must be a non-empty set")
        if FailureCategory.OTHER in self.categories:
            raise ValueError("'other' is implicit")
        return self


class LearningContext(Contract):
    feature_spec: Identifier
    names: tuple[Identifier, ...] = Field(min_length=1)
    values: tuple[float, ...]

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if len(self.names) != len(self.values):
            raise ValueError("names and values must have equal length")
        if len(set(self.names)) != len(self.names):
            raise ValueError("duplicate feature name")
        if not all(math.isfinite(v) for v in self.values):
            raise ValueError("feature values must be finite")
        return self


class StrategyChoice(Contract):
    choice_id: Identifier
    learning_policy_id: Identifier
    experiment_id: Identifier
    generation: NonNegInt
    context: LearningContext
    arm: StrategyArm
    arm_scores: dict[StrategyArm, float]
    arm_propensities: dict[StrategyArm, Probability]
    """The policy's whole choice distribution in this context (Monte-Carlo estimate for Thompson sampling)."""
    propensity: Annotated[float, Field(gt=0.0, le=1.0)]
    """Probability the policy chose this arm; never 0, so off-policy evaluation can divide by it."""
    rng_seed: int

    @model_validator(mode="after")
    def _arm_scored(self) -> Self:
        if self.arm not in self.arm_scores:
            raise ValueError("chosen arm must be scored")
        if set(self.arm_propensities) != set(self.arm_scores):
            raise ValueError("every scored arm, and only those, has a propensity")
        if self.arm_propensities[self.arm] != self.propensity:
            raise ValueError("propensity must be the chosen arm's")
        if abs(sum(self.arm_propensities.values()) - 1.0) > 1e-9:
            raise ValueError("arm propensities must sum to 1")
        return self


class ArmState(Contract):
    """Ridge regression of one arm: ``precision`` = ridge I + sum x x^T, ``moment`` = sum r x."""

    precision: tuple[tuple[float, ...], ...] = Field(min_length=1)
    moment: tuple[float, ...]
    updates: NonNegInt = 0

    @model_validator(mode="after")
    def _shape(self) -> Self:
        d = len(self.moment)
        if len(self.precision) != d or any(len(row) != d for row in self.precision):
            raise ValueError("precision must be a square matrix of the moment's size")
        if any(self.precision[i][j] != self.precision[j][i] for i in range(d) for j in range(i)):
            raise ValueError("precision must be symmetric")
        if not all(math.isfinite(v) for row in (*self.precision, self.moment) for v in row):
            raise ValueError("policy state must be finite")
        return self


class PolicyState(Contract):
    """Everything a policy version needs to choose and to learn. Its content hash is its identity: a checkpoint is
    the canonical JSON of this contract, so restoring one is exact to the last bit."""

    schema_version: Literal["policy-state/1"] = "policy-state/1"
    selector: SelectorConfig
    features: FeatureSpec
    seed: int
    arms: dict[StrategyArm, ArmState]
    applied_rewards: tuple[Identifier, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.selector.feature_spec != self.features.name:
            raise ValueError("the selector names a different feature spec")
        if set(self.arms) != set(self.selector.arms):
            raise ValueError("the state must hold exactly the selector's arms")
        if len(set(self.applied_rewards)) != len(self.applied_rewards):
            raise ValueError("a reward is applied at most once")
        if sum(a.updates for a in self.arms.values()) != len(self.applied_rewards):
            raise ValueError("every update applies one reward")
        return self


class LearningPolicyRecord(Contract):
    """One immutable policy version. The current policy of a family is its latest version: a rollback is a new
    version that restores an earlier state, so history is never rewritten."""

    policy_id: Identifier
    family: Identifier
    """The experiment whose choices this policy makes."""
    version: PosInt
    kind: PolicyChangeKind = PolicyChangeKind.INITIAL
    parent_id: Identifier | None = None
    selector: SelectorConfig
    feature_spec_hash: ContentHash
    state_hash: ContentHash
    """Hash of the :class:`PolicyState` artifact."""
    reward_id: Identifier | None = None
    restored_from: Identifier | None = None
    reason: Annotated[str, StringConstraints(max_length=2_000)] | None = None

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if (self.kind is PolicyChangeKind.INITIAL) != (self.parent_id is None):
            raise ValueError("only the initial version has no parent")
        if (self.version == 1) != (self.parent_id is None):
            raise ValueError("version 1 is the initial version")
        if (self.kind is PolicyChangeKind.UPDATE) != (self.reward_id is not None):
            raise ValueError("an update, and only an update, applies a reward")
        rollback = self.kind is PolicyChangeKind.ROLLBACK
        if rollback != (self.restored_from is not None) or rollback != bool(self.reason and self.reason.strip()):
            raise ValueError("a rollback, and only a rollback, names the restored version and a reason")
        return self
