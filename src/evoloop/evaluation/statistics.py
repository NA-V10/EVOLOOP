"""Paired statistics for a parent-vs-child comparison (research-methodology sections 5.3 and 5.4, ADR-025).

Inputs are paired outcomes: the parent and the child ran the same task with the same seed, repeat and limits. An
outcome of ``None`` is an environment fault; the whole pair is dropped (a fault never counts as a failure, and a
pair with one side missing compares nothing). A task with no complete pair is dropped too.

* Success rates are per-task means over repeats, then means over tasks.
* ``paired_diff`` = child success − parent success (the mean of per-task differences, the same number).
* The interval is a percentile paired bootstrap that resamples *tasks* with replacement, with a seeded RNG, so the
  same inputs always give the same interval. ``ci_low`` is the one-sided lower bound at ``ci_level`` (the
  non-inferiority test of section 5.4 uses it); ``ci_high`` is the matching one-sided upper bound. Together they
  are a two-sided interval at ``2·ci_level − 1``. The point estimate always lies inside: an interval that missed it
  (possible with very few distinct resamples) is widened to include it.
* Regression rate: of the tasks the parent solves (per-task success ≥ 0.5), the share the child does not.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

SOLVED_AT = 0.5


class StatisticsError(ValueError):
    pass


@dataclass(frozen=True)
class PairedOutcome:
    task_id: str
    repeat_idx: int
    parent: bool | None
    child: bool | None
    """None: an environment fault on that side."""


@dataclass(frozen=True)
class PairedStats:
    n_tasks: int
    n_pairs: int
    dropped_pairs: int
    parent_success: float
    child_success: float
    paired_diff: float
    ci_low: float
    ci_high: float
    ci_level: float
    regression_rate: float


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile of already sorted values."""
    pos = q * (len(sorted_values) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def paired_statistics(outcomes: Sequence[PairedOutcome], *, ci_level: float, resamples: int, seed: int) -> PairedStats:
    if not 0.5 < ci_level < 1.0:
        raise StatisticsError("ci_level must lie in (0.5, 1)")
    if resamples < 1:
        raise StatisticsError("at least one bootstrap resample")
    seen: set[tuple[str, int]] = set()
    per_task: dict[str, list[tuple[bool, bool]]] = {}
    dropped = 0
    for o in outcomes:
        key = (o.task_id, o.repeat_idx)
        if key in seen:
            raise StatisticsError(f"duplicate pair for task {o.task_id} repeat {o.repeat_idx}")
        seen.add(key)
        if o.parent is None or o.child is None:
            dropped += 1
            continue
        per_task.setdefault(o.task_id, []).append((o.parent, o.child))
    if not per_task:
        raise StatisticsError("no complete pairs: every pair hit an environment fault")
    tasks = sorted(per_task)
    parent_rate = [sum(p for p, _ in per_task[t]) / len(per_task[t]) for t in tasks]
    child_rate = [sum(c for _, c in per_task[t]) / len(per_task[t]) for t in tasks]
    n = len(tasks)
    parent_success = sum(parent_rate) / n
    child_success = sum(child_rate) / n
    diff = child_success - parent_success
    diffs = [c - p for p, c in zip(parent_rate, child_rate, strict=True)]
    rng = random.Random(seed)  # noqa: S311 - a reproducible bootstrap, not cryptography
    boot = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    ci_low = min(_quantile(boot, 1.0 - ci_level), diff)
    ci_high = max(_quantile(boot, ci_level), diff)
    solved = [i for i in range(n) if parent_rate[i] >= SOLVED_AT]
    regressed = [i for i in solved if child_rate[i] < SOLVED_AT]
    return PairedStats(
        n_tasks=n,
        n_pairs=sum(len(v) for v in per_task.values()),
        dropped_pairs=dropped,
        parent_success=parent_success,
        child_success=child_success,
        paired_diff=diff,
        ci_low=max(-1.0, ci_low),
        ci_high=min(1.0, ci_high),
        ci_level=ci_level,
        regression_rate=len(regressed) / len(solved) if solved else 0.0,
    )
