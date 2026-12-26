"""REPO meta-learning contracts: learning context, strategy choices and policy versions."""

from __future__ import annotations

import math
from typing import Any, Self

from pydantic import Field, model_validator

from evoloop.contracts.base import Contract
from evoloop.contracts.enums import SelectorAlgorithm, StrategyArm
from evoloop.contracts.ids import ContentHash, Identifier, NonNegInt, PosInt, Probability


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
    propensity: Probability
    """Probability the policy chose this arm (Monte-Carlo estimate for LinTS); enables off-policy evaluation."""
    rng_seed: int

    @model_validator(mode="after")
    def _arm_scored(self) -> Self:
        if self.arm not in self.arm_scores:
            raise ValueError("chosen arm must be scored")
        return self


class LearningPolicyRecord(Contract):
    policy_id: Identifier
    family: Identifier
    version: PosInt
    parent_id: Identifier | None = None
    algorithm: SelectorAlgorithm
    hyperparams: dict[str, Any]
    feature_spec: Identifier
    state_hash: ContentHash
