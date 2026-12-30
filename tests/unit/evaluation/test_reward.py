"""M0-T7: rewards come only from evaluation records, via the evaluation plane's issuer."""

from __future__ import annotations

import inspect

import pytest
from pydantic import ValidationError

from evoloop.contracts.enums import EvalStage, RewardAggregate
from evoloop.contracts.evaluation import RewardComponents, VerifiedReward, _register_reward_issuer
from evoloop.contracts.experiment import RewardConfig
from evoloop.evaluation.reward import RewardInputError, candidate_reward, issue_reward, load_reward
from tests.factories import comparison

CFG = RewardConfig(lambda_cost=0.02, lambda_regression=0.5, lambda_safety=1.0, reference_cost_usd=1.0)


def _reward_payload() -> dict[str, object]:
    comps = RewardComponents(delta_p=0.1, cost_term=0.0, regression_term=0.0, safety_term=0.0, raw=0.1, clipped=0.1)
    return {
        "reward_id": "rw-x",
        "choice_id": "c",
        "comparison_ids": ["cmp"],
        "reward": 0.1,
        "components": comps.model_dump(mode="json"),
        "cost_usd": 0.0,
    }


def test_direct_construction_is_refused() -> None:
    with pytest.raises(ValidationError, match=r"only be issued by evoloop\.evaluation"):
        VerifiedReward(**_reward_payload())  # type: ignore[arg-type]


def test_validate_without_or_with_wrong_token_is_refused() -> None:
    import json

    with pytest.raises(ValidationError):
        VerifiedReward.model_validate(_reward_payload())
    with pytest.raises(ValidationError):
        VerifiedReward.model_validate(_reward_payload(), context={"reward_issuer": object()})
    with pytest.raises(ValidationError):
        VerifiedReward.model_validate_json(json.dumps(_reward_payload()))


def test_issuer_cannot_be_registered_twice() -> None:
    with pytest.raises(RuntimeError):
        _register_reward_issuer(object())


def test_issued_reward_roundtrips_through_loader() -> None:
    r = issue_reward("choice-1", [comparison()], {"cand-1": 0.5}, CFG)
    assert load_reward(r.model_dump_json()) == r
    assert r.issuer == "evaluation"
    assert r.comparison_ids == ("cmp-cand-1-screen",)


def test_reward_inputs_exclude_predictions() -> None:
    params = set(inspect.signature(issue_reward).parameters)
    assert params == {"choice_id", "comparisons", "generation_costs_usd", "config"}


def test_reward_formula_hand_computed() -> None:
    # ΔP 0.10; cost (0.5 gen + 0.5 eval)/1.0*0.02 = 0.02; regression 0.5*0.1 = 0.05 -> 0.03
    c = candidate_reward([comparison()], 0.5, CFG)
    assert c.delta_p == pytest.approx(0.10)
    assert c.cost_term == pytest.approx(0.02)
    assert c.regression_term == pytest.approx(0.05)
    assert c.clipped == pytest.approx(0.03)


def test_confirm_stage_supersedes_screen_and_costs_add_up() -> None:
    screen = comparison(stage=EvalStage.SCREEN)
    confirm = comparison(
        stage=EvalStage.CONFIRM,
        parent_success=0.5,
        child_success=0.52,
        paired_diff=0.02,
        ci_low=-0.03,
        ci_high=0.07,
        regression_rate=0.0,
        cost_usd=1.0,
    )
    c = candidate_reward([screen, confirm], 0.5, CFG)
    assert c.delta_p == pytest.approx(0.02)
    assert c.cost_term == pytest.approx(0.02 * 2.0)


def test_safety_violation_forces_minus_one() -> None:
    c = candidate_reward([comparison(safety_violations=1)], 0.0, CFG)
    assert c.clipped == -1.0


def test_clipping() -> None:
    c = candidate_reward(
        [
            comparison(
                paired_diff=-0.9,
                parent_success=0.95,
                child_success=0.05,
                ci_low=-1.0,
                ci_high=-0.5,
                regression_rate=1.0,
            )
        ],
        100.0,
        CFG,
    )
    assert c.clipped == -1.0 and c.raw < -1.0


def test_aggregation_max_and_mean() -> None:
    good = comparison("cand-a")
    bad = comparison("cand-b", safety_violations=2)
    costs = {"cand-a": 0.5, "cand-b": 0.5}
    r_max = issue_reward("ch", [good, bad], costs, CFG)
    r_mean = issue_reward("ch", [good, bad], costs, CFG.model_copy(update={"aggregate": RewardAggregate.MEAN}))
    assert r_max.reward == pytest.approx(0.03)
    assert r_mean.reward == pytest.approx((0.03 - 1.0) / 2)


def test_missing_measured_cost_or_comparisons_rejected() -> None:
    with pytest.raises(RewardInputError):
        issue_reward("ch", [comparison()], {}, CFG)
    with pytest.raises(RewardInputError):
        issue_reward("ch", [], {}, CFG)
    with pytest.raises(RewardInputError):
        candidate_reward([comparison("a"), comparison("b")], 0.0, CFG)
