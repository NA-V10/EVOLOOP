"""Research metrics (methodology section 5) as pure functions.

Conventions:
* Success rates average repeats per task first, then average over tasks.
* Environment-attributed outcomes are excluded; the count of excluded outcomes is not hidden (``n`` is reported).
* Paired metrics require identical task universes; they are computed over tasks with valid outcomes on both sides.
* Undefined values are ``MetricValue(value=None, reason=...)``, never a silent 0.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

from evoloop.contracts.enums import Attribution
from evoloop.contracts.metrics import (
    FailureObservation,
    MetricValue,
    SkillRetrievalObservation,
    TaskOutcome,
)


class PairingError(ValueError):
    """Paired metric called on outcome sets over different task universes."""


def _undefined(name: str, reason: str, n: int = 0) -> MetricValue:
    return MetricValue(name=name, value=None, n=n, reason=reason)


def _defined(name: str, value: float, n: int) -> MetricValue:
    return MetricValue(name=name, value=value, n=n)


def per_task_success(outcomes: Iterable[TaskOutcome]) -> dict[str, float]:
    """Mean success per task over repeats, excluding environment-attributed outcomes."""
    buckets: dict[str, list[bool]] = defaultdict(list)
    for o in outcomes:
        if o.attribution is not Attribution.ENVIRONMENT:
            buckets[o.task_id].append(o.passed)
    return {task: sum(v) / len(v) for task, v in buckets.items()}


def success_rate(outcomes: Sequence[TaskOutcome], name: str = "P") -> MetricValue:
    per_task = per_task_success(outcomes)
    if not per_task:
        return _undefined(name, "no gradable outcomes")
    return _defined(name, sum(per_task.values()) / len(per_task), len(per_task))


def _paired(
    current: Sequence[TaskOutcome], initial: Sequence[TaskOutcome]
) -> tuple[dict[str, float], dict[str, float], list[str]]:
    if {o.task_id for o in current} != {o.task_id for o in initial}:
        raise PairingError("paired metrics require the same task set on both sides")
    cur, ini = per_task_success(current), per_task_success(initial)
    common = sorted(set(cur) & set(ini))
    return cur, ini, common


def capability_improvement(
    current: Sequence[TaskOutcome], initial: Sequence[TaskOutcome], name: str = "delta_P"
) -> MetricValue:
    """ΔP = P_current − P_initial over paired tasks."""
    cur, ini, common = _paired(current, initial)
    if not common:
        return _undefined(name, "no task has gradable outcomes on both sides")
    diff = sum(cur[t] - ini[t] for t in common) / len(common)
    return _defined(name, diff, len(common))


def heldout_generalization(current_test: Sequence[TaskOutcome], initial_test: Sequence[TaskOutcome]) -> MetricValue:
    """GG = P_heldout_current − P_heldout_initial (pass test-split outcomes only)."""
    return capability_improvement(current_test, initial_test, name="GG")


def _ratio(name: str, numerator: MetricValue, cost_usd: float) -> MetricValue:
    if numerator.value is None:
        return _undefined(name, f"numerator undefined: {numerator.reason}", numerator.n)
    if cost_usd <= 0:
        return _undefined(name, "learning cost is zero", numerator.n)
    return _defined(name, numerator.value / cost_usd, numerator.n)


def learning_efficiency(delta_p: MetricValue, learning_cost_usd: float) -> MetricValue:
    """LE = ΔP / learning cost."""
    return _ratio("LE", delta_p, learning_cost_usd)


def cost_adjusted_generalization(gg: MetricValue, learning_cost_usd: float) -> MetricValue:
    """CAG = GG / learning cost."""
    return _ratio("CAG", gg, learning_cost_usd)


def generation_learning_efficiency(
    p_by_generation: Sequence[float], cost_by_generation: Sequence[float]
) -> list[MetricValue]:
    """LE_g = (P_g − P_{g−1}) / C_g for g = 1..G. ``p_by_generation[0]`` is the initial agent;
    ``cost_by_generation[g-1]`` is the learning cost spent during generation g."""
    if len(cost_by_generation) != len(p_by_generation) - 1:
        raise ValueError("need one cost per generation after the initial one")
    out: list[MetricValue] = []
    for g in range(1, len(p_by_generation)):
        delta = _defined("delta", p_by_generation[g] - p_by_generation[g - 1], 1)
        out.append(_ratio(f"LE_{g}", delta, cost_by_generation[g - 1]))
    return out


def recursive_learning_efficiency(le_by_generation: Sequence[MetricValue]) -> list[MetricValue]:
    """RLE_g = LE_g / LE_1 (exploratory; unstable when LE_1 is near zero)."""
    if not le_by_generation:
        return []
    base = le_by_generation[0]
    out: list[MetricValue] = []
    for g, le in enumerate(le_by_generation, start=1):
        name = f"RLE_{g}"
        if base.value is None:
            out.append(_undefined(name, f"LE_1 undefined: {base.reason}"))
        elif base.value == 0:
            out.append(_undefined(name, "LE_1 is zero"))
        elif le.value is None:
            out.append(_undefined(name, f"LE_{g} undefined: {le.reason}"))
        else:
            out.append(_defined(name, le.value / base.value, 1))
    return out


def failure_recurrence(observations: Sequence[FailureObservation]) -> MetricValue:
    """FR = recurring failures / observed failures."""
    if not observations:
        return _undefined("FR", "no failures observed")
    recurring = sum(1 for o in observations if o.targeted_lesson_active)
    return _defined("FR", recurring / len(observations), len(observations))


def knowledge_utilization(observations: Sequence[SkillRetrievalObservation]) -> MetricValue:
    """KU = successfully applied retrieved skills / retrieved skills (applied = invoked and run passed)."""
    if not observations:
        return _undefined("KU", "no skills retrieved")
    applied = sum(1 for o in observations if o.invoked and o.run_passed)
    return _defined("KU", applied / len(observations), len(observations))


def improvement_acceptance_rate(promoted: int, evaluated: int) -> MetricValue:
    """IAR = verified promoted candidates / evaluated candidates."""
    if promoted < 0 or evaluated < 0 or promoted > evaluated:
        raise ValueError("need 0 <= promoted <= evaluated")
    if evaluated == 0:
        return _undefined("IAR", "no candidates evaluated")
    return _defined("IAR", promoted / evaluated, evaluated)


def regression_rate(parent: Sequence[TaskOutcome], child: Sequence[TaskOutcome]) -> MetricValue:
    """Σ_t max(0, p_parent(t) − p_child(t)) / Σ_t p_parent(t) over paired tasks.

    With one repeat this is exactly "tasks solved by parent but not by child / tasks solved by parent".
    """
    chi, par, common = _paired(child, parent)
    solved = sum(par[t] for t in common)
    if not common:
        return _undefined("regression_rate", "no task has gradable outcomes on both sides")
    if solved == 0:
        return _undefined("regression_rate", "parent solved no paired task", len(common))
    lost = sum(max(0.0, par[t] - chi[t]) for t in common)
    return _defined("regression_rate", lost / solved, len(common))


def metric_map(values: Iterable[MetricValue]) -> Mapping[str, MetricValue]:
    out: dict[str, MetricValue] = {}
    for v in values:
        if v.name in out:
            raise ValueError(f"duplicate metric {v.name}")
        out[v.name] = v
    return out
