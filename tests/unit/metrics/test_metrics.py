"""M0-T9: metric definitions against hand-computed fixtures, including edge cases."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from evoloop.contracts.enums import Attribution, FailureCategory
from evoloop.contracts.metrics import FailureObservation, MetricValue, SkillRetrievalObservation, TaskOutcome
from evoloop.metrics.core import (
    PairingError,
    capability_improvement,
    cost_adjusted_generalization,
    failure_recurrence,
    generation_learning_efficiency,
    heldout_generalization,
    improvement_acceptance_rate,
    knowledge_utilization,
    learning_efficiency,
    metric_map,
    recursive_learning_efficiency,
    regression_rate,
    success_rate,
)


def outcomes(spec: dict[str, list[bool]], env: tuple[str, ...] = ()) -> list[TaskOutcome]:
    out = [TaskOutcome(task_id=t, repeat_idx=i, passed=p) for t, ps in spec.items() for i, p in enumerate(ps)]
    out += [TaskOutcome(task_id=t, passed=False, attribution=Attribution.ENVIRONMENT) for t in env]
    return out


def test_success_rate_averages_repeats_then_tasks_and_excludes_env() -> None:
    # t1: 1/2, t2: 1/1, t3 environment-only -> excluded. P = (0.5 + 1) / 2
    p = success_rate(outcomes({"t1": [True, False], "t2": [True]}, env=("t3",)))
    assert p.value == pytest.approx(0.75)
    assert p.n == 2


def test_success_rate_undefined_without_outcomes() -> None:
    p = success_rate(outcomes({}, env=("t1",)))
    assert p.value is None and p.reason == "no gradable outcomes"


def test_delta_p_paired_and_negative() -> None:
    initial = outcomes({"t1": [True], "t2": [True], "t3": [False]})
    current = outcomes({"t1": [True], "t2": [False], "t3": [False]})
    d = capability_improvement(current, initial)
    assert d.value == pytest.approx(-1 / 3) and d.n == 3


def test_delta_p_uses_tasks_gradable_on_both_sides() -> None:
    initial = outcomes({"t1": [False], "t2": [False]})
    current = outcomes({"t1": [True]}, env=("t2",))
    d = capability_improvement(current, initial)
    assert d.value == pytest.approx(1.0) and d.n == 1


def test_paired_metrics_refuse_different_task_universes() -> None:
    with pytest.raises(PairingError):
        capability_improvement(outcomes({"t1": [True]}), outcomes({"t2": [True]}))


def test_learning_efficiency_and_cag() -> None:
    d = capability_improvement(outcomes({"t1": [True], "t2": [False]}), outcomes({"t1": [False], "t2": [False]}))
    le = learning_efficiency(d, 50.0)
    assert le.value == pytest.approx(0.5 / 50.0)
    gg = heldout_generalization(outcomes({"t1": [True]}), outcomes({"t1": [False]}))
    assert gg.name == "GG" and gg.value == 1.0
    assert cost_adjusted_generalization(gg, 4.0).value == pytest.approx(0.25)


def test_zero_cost_and_undefined_numerator_give_reasons() -> None:
    d = MetricValue(name="delta_P", value=0.1, n=10)
    assert learning_efficiency(d, 0.0).reason == "learning cost is zero"
    undefined = MetricValue(name="delta_P", value=None, n=0, reason="no gradable outcomes")
    assert learning_efficiency(undefined, 10.0).reason == "numerator undefined: no gradable outcomes"


def test_generation_le_and_rle() -> None:
    les = generation_learning_efficiency([0.40, 0.50, 0.55, 0.50], [10.0, 10.0, 0.0])
    assert [m.value for m in les[:2]] == [pytest.approx(0.01), pytest.approx(0.005)]
    assert les[2].value is None and les[2].reason == "learning cost is zero"
    rle = recursive_learning_efficiency(les)
    assert rle[0].value == pytest.approx(1.0)
    assert rle[1].value == pytest.approx(0.5)
    assert rle[2].value is None and rle[2].reason is not None and "LE_3 undefined" in rle[2].reason


def test_rle_undefined_when_first_generation_flat() -> None:
    rle = recursive_learning_efficiency(generation_learning_efficiency([0.4, 0.4, 0.5], [5.0, 5.0]))
    assert all(m.value is None and m.reason == "LE_1 is zero" for m in rle)


def test_generation_le_shape_check() -> None:
    with pytest.raises(ValueError, match="one cost per generation"):
        generation_learning_efficiency([0.1, 0.2], [1.0, 1.0])


def test_failure_recurrence() -> None:
    obs = [
        FailureObservation(failure_id=f"f{i}", category=FailureCategory.PLANNING, targeted_lesson_active=(i == 0))
        for i in range(4)
    ]
    assert failure_recurrence(obs).value == pytest.approx(0.25)
    assert failure_recurrence([]).reason == "no failures observed"


def test_knowledge_utilization_counts_only_invoked_and_successful() -> None:
    obs = [
        SkillRetrievalObservation(trajectory_id="a", skill_id="s", invoked=True, run_passed=True),
        SkillRetrievalObservation(trajectory_id="b", skill_id="s", invoked=True, run_passed=False),
        SkillRetrievalObservation(trajectory_id="c", skill_id="s", invoked=False, run_passed=True),
    ]
    assert knowledge_utilization(obs).value == pytest.approx(1 / 3)
    assert knowledge_utilization([]).value is None


def test_improvement_acceptance_rate() -> None:
    assert improvement_acceptance_rate(2, 8).value == pytest.approx(0.25)
    assert improvement_acceptance_rate(0, 0).reason == "no candidates evaluated"
    with pytest.raises(ValueError, match="promoted <= evaluated"):
        improvement_acceptance_rate(3, 2)


def test_regression_rate() -> None:
    parent = outcomes({"t1": [True], "t2": [True], "t3": [True], "t4": [False]})
    child = outcomes({"t1": [True], "t2": [False], "t3": [False], "t4": [True]})
    rr = regression_rate(parent, child)
    assert rr.value == pytest.approx(2 / 3) and rr.n == 4
    nothing = outcomes({"t1": [False]})
    assert regression_rate(nothing, nothing).reason == "parent solved no paired task"


def test_regression_rate_fractional_with_repeats() -> None:
    parent = outcomes({"t1": [True, True], "t2": [True, False]})
    child = outcomes({"t1": [True, False], "t2": [True, True]})
    # lost = max(0, 1-0.5) + max(0, 0.5-1) = 0.5 ; solved = 1 + 0.5
    assert regression_rate(parent, child).value == pytest.approx(0.5 / 1.5)


def test_metric_value_invariant_and_map() -> None:
    with pytest.raises(ValidationError):
        MetricValue(name="P", value=0.5, n=1, reason="both")
    with pytest.raises(ValidationError):
        MetricValue(name="P", value=None, n=0)
    with pytest.raises(ValueError, match="duplicate"):
        metric_map([MetricValue(name="P", value=1.0, n=1), MetricValue(name="P", value=0.0, n=1)])
