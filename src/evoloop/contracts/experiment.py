"""Experiment configuration (data-model.md section 4).

Only the ``learning`` block (plus name, baseline and seed) may differ between configurations that are compared;
``evoloop.experiments.fairness`` enforces that. ``baseline`` and ``learning`` must agree (methodology section 3.1).
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from evoloop.contracts.base import Contract
from evoloop.contracts.benchmark import SemVer
from evoloop.contracts.enums import Baseline, RewardAggregate, SelectorAlgorithm, StrategyArm, Workload
from evoloop.contracts.ids import ContentHash, Identifier, NonNegFloat, NonNegInt, PosInt, Probability
from evoloop.contracts.sandbox import SandboxSpec
from evoloop.contracts.task import ExecutionLimits

Fraction = Annotated[float, Field(ge=-1.0, le=1.0)]


class BenchmarkRef(Contract):
    name: Identifier
    version: SemVer
    manifest_hash: ContentHash


class LearningBudget(Contract):
    learning_usd: NonNegFloat
    train_exposures: NonNegInt


class Schedule(Contract):
    generations: NonNegInt
    train_batch: PosInt
    candidates_per_choice: PosInt = 2
    test_checkpoints: tuple[NonNegInt, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _checkpoints(self) -> Self:
        cps = self.test_checkpoints
        if list(cps) != sorted(set(cps)):
            raise ValueError("test_checkpoints must be strictly increasing")
        if cps[0] != 0:
            raise ValueError("test_checkpoints must include generation 0 (the initial agent)")
        if cps[-1] > self.generations:
            raise ValueError("test checkpoint beyond the last generation")
        return self


class PromotionRule(Contract):
    """Pre-registered promotion rule (methodology section 5.4). Its hash is recorded on every comparison."""

    screen_tasks: PosInt = 20
    screen_reject_below: Fraction = -0.05
    delta_min: Fraction = 0.03
    noninferiority_margin: Fraction = -0.02
    max_regression_rate: Probability = 0.10
    confirm_repeats: PosInt = 2
    ci_level: Annotated[float, Field(gt=0.5, lt=1.0)] = 0.90
    bootstrap_resamples: Annotated[int, Field(ge=1_000)] = 10_000


class RewardConfig(Contract):
    lambda_cost: NonNegFloat = 0.02
    lambda_regression: NonNegFloat = 0.5
    lambda_safety: NonNegFloat = 1.0
    aggregate: RewardAggregate = RewardAggregate.MAX
    reference_cost_usd: Annotated[float, Field(gt=0.0)] = 1.0
    """Normaliser for candidate cost (ĉ = cost / reference)."""


class SelectorConfig(Contract):
    algorithm: SelectorAlgorithm
    feature_spec: Identifier = "repo-v1"
    prior_variance: Annotated[float, Field(gt=0.0)] = 1.0
    ridge: Annotated[float, Field(gt=0.0)] = 1.0
    ucb_alpha: Annotated[float, Field(gt=0.0)] | None = None
    fixed_arm: StrategyArm | None = None
    arms: tuple[StrategyArm, ...] = tuple(StrategyArm)

    @model_validator(mode="after")
    def _algorithm_params(self) -> Self:
        if (self.algorithm is SelectorAlgorithm.LIN_UCB) != (self.ucb_alpha is not None):
            raise ValueError("ucb_alpha is required for lin_ucb and only for lin_ucb")
        if (self.algorithm is SelectorAlgorithm.FIXED_ARM) != (self.fixed_arm is not None):
            raise ValueError("fixed_arm is required for fixed_arm and only for fixed_arm")
        if len(set(self.arms)) != len(self.arms) or not self.arms:
            raise ValueError("arms must be a non-empty set")
        return self


class LearningConfig(Contract):
    reflection: bool
    memory: bool
    consolidation: bool
    evolution: bool
    selector: SelectorConfig | None = None
    reward: RewardConfig | None = None

    @model_validator(mode="after")
    def _dependencies(self) -> Self:
        if self.consolidation and not self.memory:
            raise ValueError("consolidation requires memory")
        if self.evolution and not self.consolidation:
            raise ValueError("evolution requires consolidation (B3/B4 extend B2)")
        if self.evolution != (self.selector is not None) or self.evolution != (self.reward is not None):
            raise ValueError("selector and reward are required exactly when evolution is enabled")
        return self


_BASELINE_FLAGS: dict[Baseline, tuple[bool, bool, bool, bool]] = {
    # reflection, memory, consolidation, evolution
    Baseline.B0: (False, False, False, False),
    Baseline.B1: (True, True, False, False),
    Baseline.B2: (True, True, True, False),
    Baseline.B3: (True, True, True, True),
    Baseline.B4: (True, True, True, True),
}
_ADAPTIVE = {SelectorAlgorithm.LIN_TS, SelectorAlgorithm.LIN_UCB}


class ExperimentConfig(Contract):
    schema_version: Literal["experiment/1"] = "experiment/1"
    name: Identifier
    baseline: Baseline
    seed: int
    benchmark: BenchmarkRef
    initial_agent_version: ContentHash
    models: dict[Workload, ContentHash]
    limits: ExecutionLimits
    sandbox: SandboxSpec = SandboxSpec()
    budget: LearningBudget
    schedule: Schedule
    promotion: PromotionRule = PromotionRule()
    learning: LearningConfig

    @model_validator(mode="after")
    def _baseline_matches_learning(self) -> Self:
        missing = set(Workload) - set(self.models)
        if missing:
            raise ValueError(f"models must bind every workload; missing {sorted(missing)}")
        if self.baseline is Baseline.ABLATION:
            return self
        lc = self.learning
        flags = (lc.reflection, lc.memory, lc.consolidation, lc.evolution)
        if flags != _BASELINE_FLAGS[self.baseline]:
            raise ValueError(f"learning flags {flags} do not match baseline {self.baseline.value}")
        algorithm = lc.selector.algorithm if lc.selector is not None else None
        if self.baseline is Baseline.B3 and algorithm is not SelectorAlgorithm.UNIFORM:
            raise ValueError("B3 uses the uniform (non-adaptive) strategy selector")
        if self.baseline is Baseline.B4 and algorithm not in _ADAPTIVE:
            raise ValueError("B4 uses an adaptive contextual-bandit selector (lin_ts or lin_ucb)")
        return self
