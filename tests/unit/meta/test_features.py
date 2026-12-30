"""Context features (methodology section 6.2) and the meta-learning contracts."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from evoloop.contracts.enums import FailureCategory, PolicyChangeKind, SelectorAlgorithm, StrategyArm
from evoloop.contracts.experiment import SelectorConfig
from evoloop.contracts.meta import FeatureSpec, LearningContext, LearningPolicyRecord, StrategyChoice
from evoloop.meta.features import ArmHistory, CycleStats, FeatureError, build_context, design, dimension
from tests import factories

SPEC = FeatureSpec()
ARMS = tuple(StrategyArm)
A = StrategyArm.WORKFLOW


def cycle(category: FailureCategory | None = FailureCategory.PLANNING, **kw: float) -> CycleStats:
    values: dict[str, float] = {"recurrence": 0.4, "median_steps": 10.0, "median_files": 2.0} | kw
    return CycleStats(generation=3, dominant_category=category, knowledge_items=5, **values)


def test_features_by_hand() -> None:
    history = {A: ArmHistory(rewards=(0.5, 0.1), costs_usd=(0.2, 0.4), risks=(0.0, 1.0, 0.5))}
    x = design(SPEC, build_context(SPEC, cycle(), history, ARMS), A)
    assert x == pytest.approx(
        (
            *(1.0, 0.0, 0.0, 0.0, 0.0),
            *(0.4, 0.25, math.log(3) / math.log(6), math.log(6) / math.log(21), math.log(4) / math.log(21)),
            *(0.6 / 4, math.log(1.3) / math.log(2), 2.5 / 5),
        )
    )
    assert len(x) == dimension(SPEC) == 13
    # an arm sees its own history only; an arm without one gets the prior
    other = design(SPEC, build_context(SPEC, cycle(), history, ARMS), StrategyArm.TOOL_POLICY)
    assert other[:10] == x[:10] and other[10:] == (0.0, 0.0, 0.5)


@pytest.mark.parametrize("category", [None, *FailureCategory])
def test_exactly_one_category_is_hot(category: FailureCategory | None) -> None:
    x = design(SPEC, build_context(SPEC, cycle(category), {}, ARMS), A)
    assert sum(x[:5]) == 1.0
    assert (x[4] == 1.0) == (category not in SPEC.categories)


def test_features_stay_on_their_scale() -> None:
    huge = CycleStats(10_000, None, 1.0, 1e6, 1e6, 10**6)
    history = {A: ArmHistory(rewards=(-1.0,) * 50, costs_usd=(1e6,), risks=(1.0,) * 50)}
    assert all(-1.0 <= v <= 1.0 for v in build_context(SPEC, huge, history, ARMS).values)
    with pytest.raises(FeatureError, match="share"):
        build_context(SPEC, cycle(recurrence=1.2), {}, ARMS)
    with pytest.raises(FeatureError, match="negative"):
        build_context(SPEC, cycle(median_steps=-1.0), {}, ARMS)


def test_a_context_must_match_the_policys_features() -> None:
    ctx = build_context(SPEC, cycle(), {}, (A,))
    with pytest.raises(FeatureError, match="feature spec"):
        design(FeatureSpec(name="other"), ctx, A)
    with pytest.raises(FeatureError, match="no feature"):
        design(SPEC, ctx, StrategyArm.TOOL_POLICY)
    with pytest.raises(ValidationError, match="implicit"):
        FeatureSpec(categories=(FailureCategory.OTHER,))
    with pytest.raises(ValidationError, match="finite"):
        LearningContext(feature_spec="f", names=("a",), values=(math.inf,))


def test_strategy_choice_needs_a_consistent_distribution() -> None:
    good = factories.all_examples()[StrategyChoice].model_dump(mode="json")
    for change in (
        {"arm_propensities": {"planning_policy": 0.61, "workflow": 0.5}},
        {"arm_propensities": {"planning_policy": 1.0}},
        {"propensity": 0.5},
        {"propensity": 0.0, "arm_propensities": {"planning_policy": 0.0, "workflow": 1.0}},
    ):
        with pytest.raises(ValidationError):
            StrategyChoice.model_validate(good | change)


def test_policy_records_say_how_they_came_to_be() -> None:
    base = {
        "policy_id": "p2",
        "family": "exp",
        "version": 2,
        "parent_id": "p1",
        "selector": SelectorConfig(algorithm=SelectorAlgorithm.UNIFORM),
        "feature_spec_hash": factories.H,
        "state_hash": factories.H2,
    }
    LearningPolicyRecord(**base, kind=PolicyChangeKind.UPDATE, reward_id="rw-1")
    LearningPolicyRecord(**base, kind=PolicyChangeKind.ROLLBACK, restored_from="p1", reason="bad reward")
    for bad in (
        {"kind": "update"},
        {"kind": "initial"},
        {"kind": "rollback", "restored_from": "p1"},
        {"kind": "rollback", "restored_from": "p1", "reason": "  "},
        {"kind": "update", "reward_id": "rw-1", "restored_from": "p1", "reason": "x"},
        {"kind": "initial", "parent_id": None},
    ):
        with pytest.raises(ValidationError):
            LearningPolicyRecord(**(base | bad))
