"""Context features of the REPO meta-policy (methodology section 6.2).

A context holds shared features (what the cycle's failures look like) and, per arm, that arm's history. The model of
an arm sees the shared features plus its own history only (:func:`design`): 13 numbers for ``repo-v1``, each on a
fixed scale of about [0, 1] ([-1, 1] for rewards). The category one-hot always sums to 1, so it is the intercept.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from evoloop.contracts.enums import FailureCategory, StrategyArm
from evoloop.contracts.meta import FeatureSpec, LearningContext

RISK_PRIOR = 0.5
SHARED = ("recurrence", "steps", "files", "knowledge", "generation")
PER_ARM = ("mean_reward", "mean_cost", "risk")


class FeatureError(ValueError):
    pass


@dataclass(frozen=True)
class CycleStats:
    """The train batch of one cycle (train-split material only)."""

    generation: int
    dominant_category: FailureCategory | None
    """Most frequent model-attributed failure category; None if nothing failed."""
    recurrence: float
    """Share of the batch's tasks in the largest failure cluster of the dominant category."""
    median_steps: float
    median_files: float
    knowledge_items: int
    """Active knowledge items that apply to the dominant category."""


@dataclass(frozen=True)
class ArmHistory:
    rewards: tuple[float, ...] = ()
    """Verified rewards of past choices of this arm."""
    costs_usd: tuple[float, ...] = ()
    risks: tuple[float, ...] = ()
    """One per past candidate: low 0, medium 0.5, high or invalid 1."""


def _log(value: float, scale: float) -> float:
    return min(1.0, math.log1p(value) / math.log1p(scale))


def _shrunk(values: tuple[float, ...], prior: float, count: float) -> float:
    return (math.fsum(values) + prior * count) / (len(values) + count)


def category_names(spec: FeatureSpec) -> tuple[str, ...]:
    return (*(f"category.{c.value}" for c in spec.categories), "category.other")


def build_context(
    spec: FeatureSpec, cycle: CycleStats, history: Mapping[StrategyArm, ArmHistory], arms: tuple[StrategyArm, ...]
) -> LearningContext:
    if not 0.0 <= cycle.recurrence <= 1.0:
        raise FeatureError("recurrence is a share of the batch")
    if min(cycle.generation, cycle.median_steps, cycle.median_files, cycle.knowledge_items) < 0:
        raise FeatureError("cycle statistics cannot be negative")
    dominant = cycle.dominant_category
    hot = f"category.{dominant.value}" if dominant in spec.categories and dominant else "category.other"
    features = {name: float(name == hot) for name in category_names(spec)}
    features |= {
        "recurrence": cycle.recurrence,
        "steps": min(1.0, cycle.median_steps / spec.steps_scale),
        "files": _log(cycle.median_files, spec.files_scale),
        "knowledge": _log(cycle.knowledge_items, spec.knowledge_scale),
        "generation": _log(cycle.generation, spec.generation_scale),
    }
    for arm in arms:
        h = history.get(arm, ArmHistory())
        mean_cost = math.fsum(h.costs_usd) / len(h.costs_usd) if h.costs_usd else 0.0
        features[f"{arm.value}.mean_reward"] = _shrunk(h.rewards, 0.0, spec.prior_count)
        features[f"{arm.value}.mean_cost"] = _log(mean_cost, spec.cost_scale_usd)
        features[f"{arm.value}.risk"] = _shrunk(h.risks, RISK_PRIOR, spec.prior_count)
    return LearningContext(feature_spec=spec.name, names=tuple(features), values=tuple(features.values()))


def design(spec: FeatureSpec, context: LearningContext, arm: StrategyArm) -> tuple[float, ...]:
    """The feature vector of one arm's model."""
    if context.feature_spec != spec.name:
        raise FeatureError(f"context uses feature spec {context.feature_spec}, the policy {spec.name}")
    values = dict(zip(context.names, context.values, strict=True))
    try:
        return tuple(values[n] for n in (*category_names(spec), *SHARED, *(f"{arm.value}.{p}" for p in PER_ARM)))
    except KeyError as exc:
        raise FeatureError(f"context has no feature {exc}") from exc


def dimension(spec: FeatureSpec) -> int:
    return len(spec.categories) + 1 + len(SHARED) + len(PER_ARM)
