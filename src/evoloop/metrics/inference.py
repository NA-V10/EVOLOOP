"""Statistical tests of the analysis plan (methodology section 7), as pure functions on paired per-task results.

No external statistics package: every procedure is short, seeded where it resamples, and checked in the tests against
exact values. A *cell* is one (seed, task) value; each seed is one learning run and all seeds share the same tasks.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

EXACT_FLIPS = 14
EXACT_RANKS = 60


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    n_seeds: int
    n_tasks: int


def _quantile(ordered: Sequence[float], q: float) -> float:
    pos = q * (len(ordered) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def hierarchical_bootstrap(
    cells: Mapping[int, Mapping[str, float]],
    stratum: Mapping[str, str],
    *,
    ci_level: float,
    resamples: int,
    seed: int,
) -> Interval:
    """Mean over seeds of the mean over tasks, with a two-sided percentile interval.

    Each resample draws seeds with replacement and tasks with replacement within each stratum (repository). The task
    draw is shared by all seeds, because every seed ran the same tasks: drawing tasks separately per seed would treat
    them as different tasks and make the interval too narrow. With one seed only tasks are resampled, so the interval
    says nothing about variation between learning runs. A cell missing in a seed is skipped there.
    """
    seeds = sorted(s for s, row in cells.items() if row)
    tasks = sorted({t for s in seeds for t in cells[s]})
    if not seeds:
        raise ValueError("no results to resample")

    def mean(drawn_seeds: Sequence[int], drawn_tasks: Sequence[str]) -> float | None:
        rows = []
        for s in drawn_seeds:
            row = cells[s]
            values = [row[t] for t in drawn_tasks if t in row]
            if values:
                rows.append(sum(values) / len(values))
        return sum(rows) / len(rows) if rows else None

    estimate = mean(seeds, tasks)
    assert estimate is not None  # noqa: S101 - every kept seed has a value
    strata: dict[str, list[str]] = {}
    for t in tasks:
        strata.setdefault(stratum[t], []).append(t)
    groups = [strata[k] for k in sorted(strata)]
    rng = random.Random(seed)  # noqa: S311 - a reproducible bootstrap, not cryptography
    draws = []
    for _ in range(resamples):
        value = mean(rng.choices(seeds, k=len(seeds)), [t for g in groups for t in rng.choices(g, k=len(g))])
        if value is not None:
            draws.append(value)
    draws.sort()
    tail = (1.0 - ci_level) / 2.0
    low, high = _quantile(draws, tail), _quantile(draws, 1.0 - tail)
    return Interval(estimate, min(low, estimate), max(high, estimate), len(seeds), len(tasks))


def mcnemar_exact(gained: int, lost: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pairs."""
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(gained, lost) + 1))
    return min(1.0, 2.0 * tail / 2**n)


def paired_permutation(differences: Sequence[float], *, permutations: int, seed: int) -> float:
    """Two-sided sign-flip test of a zero mean. Exact when few differences are non-zero, else Monte Carlo with the
    observed arrangement counted, so p is never 0."""
    values = [d for d in differences if d != 0.0]
    if not values:
        return 1.0
    observed = abs(math.fsum(values)) - 1e-12
    n = len(values)
    if n <= EXACT_FLIPS:
        hits = sum(
            abs(math.fsum(v if mask >> i & 1 else -v for i, v in enumerate(values))) >= observed for mask in range(2**n)
        )
        return float(hits / 2**n)
    rng = random.Random(seed)  # noqa: S311
    hits = 0
    for _ in range(permutations):
        mask = rng.getrandbits(n)
        hits += abs(math.fsum(v if mask >> i & 1 else -v for i, v in enumerate(values))) >= observed
    return (hits + 1) / (permutations + 1)


def student_t_p(t: float, df: int) -> float:
    """Two-sided p-value of Student's t (exact finite series for whole degrees of freedom)."""
    if df < 1:
        raise ValueError("at least one degree of freedom")
    theta = math.atan2(abs(t), math.sqrt(df))
    cos2 = math.cos(theta) ** 2
    odd = df % 2
    term = math.cos(theta) if odd else 1.0
    total = term if df > 1 else 0.0
    for k in range(3 if odd else 2, df - 1, 2):
        term *= cos2 * (k - 1) / k
        total += term
    inside = math.sin(theta) * total
    if odd:
        inside = 2.0 / math.pi * (theta + inside)
    return min(1.0, max(0.0, 1.0 - inside))


def runs_t_test(per_run: Sequence[float]) -> float | None:
    """Two-sided paired t-test with one difference per seed: is the difference larger than the luck of single
    learning runs explains? None with fewer than two runs, which say nothing about that luck."""
    n = len(per_run)
    if n < 2:
        return None
    mean = math.fsum(per_run) / n
    spread = math.sqrt(math.fsum((d - mean) ** 2 for d in per_run) / (n - 1) / n)
    if spread < 1e-12:
        return 1.0 if abs(mean) < 1e-12 else 0.0
    return student_t_p(mean / spread, n - 1)


def wilcoxon_signed_rank(differences: Sequence[float]) -> float:
    """Two-sided p-value; zeros are dropped and ties share their mean rank. Exact up to 60 differences, then the
    normal approximation with tie correction and continuity correction."""
    values = sorted((d for d in differences if d != 0.0), key=abs)
    n = len(values)
    if n == 0:
        return 1.0
    doubled: list[int] = []  # twice the rank, so shared ranks stay integers
    ties = 0.0
    i = 0
    while i < n:
        j = i
        while j < n and math.isclose(abs(values[j]), abs(values[i]), rel_tol=1e-9):
            j += 1
        doubled += [i + 1 + j] * (j - i)
        ties += (j - i) ** 3 - (j - i)
        i = j
    plus = sum(r for r, v in zip(doubled, values, strict=True) if v > 0)
    total = sum(doubled)
    small = min(plus, total - plus)
    if n <= EXACT_RANKS:
        ways = [1] + [0] * total
        for r in doubled:
            for s in range(total, r - 1, -1):
                ways[s] += ways[s - r]
        return min(1.0, 2.0 * sum(ways[: small + 1]) / 2**n)
    mean = n * (n + 1) / 4.0
    variance = n * (n + 1) * (2 * n + 1) / 24.0 - ties / 48.0
    z = (abs(small / 2.0 - mean) - 0.5) / math.sqrt(variance)
    return min(1.0, math.erfc(max(0.0, z) / math.sqrt(2.0)))


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values."""
    adjusted: dict[str, float] = {}
    running = 0.0
    m = len(p_values)
    for i, (name, p) in enumerate(sorted(p_values.items(), key=lambda kv: (kv[1], kv[0]))):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[name] = running
    return adjusted


def mean_success_over_cost(points: Sequence[tuple[float, float]], upto: float) -> float | None:
    """Average success over learning cost 0 to ``upto``: the area under the success-vs-cost curve, normalised.
    ``points`` are (cumulative cost, success) at the checkpoints; the agent keeps a success rate until the next
    checkpoint shows another. None if ``upto`` is not positive."""
    if upto <= 0 or not points:
        return None
    ordered = sorted(points, key=lambda p: p[0])
    area = 0.0
    for i, (cost, success) in enumerate(ordered):
        end = ordered[i + 1][0] if i + 1 < len(ordered) else upto
        area += success * max(0.0, min(end, upto) - min(cost, upto))
    return area / upto
