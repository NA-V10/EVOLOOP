"""The analysis plan's statistics against exact, brute-forced or published values."""

from __future__ import annotations

import itertools
import math
import random

import pytest

from evoloop.metrics.inference import (
    hierarchical_bootstrap,
    holm,
    mcnemar_exact,
    mean_success_over_cost,
    paired_permutation,
    runs_t_test,
    student_t_p,
    wilcoxon_signed_rank,
)


def test_mcnemar_is_the_two_sided_binomial_test() -> None:
    assert mcnemar_exact(0, 0) == 1.0 and mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(5, 0) == mcnemar_exact(0, 5) == pytest.approx(2 / 32)
    assert mcnemar_exact(8, 1) == pytest.approx(2 * (1 + 9) / 512)


def test_the_permutation_test_is_exact_for_few_differences_and_agrees_with_monte_carlo() -> None:
    assert paired_permutation([0.0, 0.0], permutations=1000, seed=1) == 1.0
    assert paired_permutation([1.0] * 5 + [0.0] * 9, permutations=1000, seed=1) == pytest.approx(2 / 32)
    values = [0.5, -0.25, 1.0, 1.0, 0.75, -0.5, 1.0, 0.25]
    brute = [abs(sum(s * v for s, v in zip(signs, values, strict=True))) for signs in
             itertools.product((1, -1), repeat=8)]  # fmt: skip
    exact = sum(b >= abs(sum(values)) - 1e-9 for b in brute) / 256
    assert paired_permutation(values, permutations=1000, seed=1) == pytest.approx(exact)
    # 20 non-zero differences: sampled, never 0, reproducible, and close to the binomial tail it estimates
    many = [1.0] * 15 + [-1.0] * 5
    tail = 2 * sum(math.comb(20, k) for k in range(6)) / 2**20
    sampled = paired_permutation(many, permutations=20_000, seed=3)
    assert sampled == paired_permutation(many, permutations=20_000, seed=3)
    assert sampled == pytest.approx(tail, abs=0.005)
    assert paired_permutation([1.0] * 40, permutations=1000, seed=3) == pytest.approx(1 / 1001)


def test_wilcoxon_is_exact_with_ties_and_its_approximation_is_close() -> None:
    assert wilcoxon_signed_rank([0.0]) == 1.0
    assert wilcoxon_signed_rank([1, 2, 3, 4, 5]) == pytest.approx(2 / 32)
    values = [1.0, 1.0, -1.0, 2.0, 3.0, -2.0, 4.0]  # ranks 2 2 2 4.5 6 4.5 7
    ranks = [2, 2, 2, 4.5, 6, 4.5, 7]
    observed = min(sum(r for r, v in zip(ranks, values, strict=True) if v > 0), 6.5)
    brute = [sum(r for r, up in zip(ranks, ups, strict=True) if up) for ups in itertools.product((0, 1), repeat=7)]
    assert wilcoxon_signed_rank(values) == pytest.approx(2 * sum(b <= observed for b in brute) / 128)
    rng = random.Random(1)
    sample = [rng.gauss(0.25, 1.0) for _ in range(61)]  # one more than the exact limit
    assert wilcoxon_signed_rank(sample) == pytest.approx(wilcoxon_signed_rank(sample[:60]), abs=0.05)


def test_holm_steps_down_and_never_decreases() -> None:
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert adjusted == pytest.approx({"d": 0.02, "a": 0.03, "c": 0.06, "b": 0.06})
    assert holm({"a": 0.9, "b": 0.8}) == {"b": 1.0, "a": 1.0} and holm({}) == {}


def _cells(seeds: int, tasks: int, rng: random.Random, task_sd: float) -> dict[int, dict[str, float]]:
    effect = [rng.gauss(0.0, task_sd) for _ in range(tasks)]
    return {s: {f"t{i}": effect[i] + rng.gauss(0.0, 0.1) for i in range(tasks)} for s in range(seeds)}


def test_the_bootstrap_estimates_the_mean_and_covers_it_when_seeds_share_tasks() -> None:
    cells = {1: {"a": 1.0, "b": 0.0}, 2: {"a": 1.0, "b": 1.0}}
    i = hierarchical_bootstrap(cells, {"a": "r", "b": "r"}, ci_level=0.95, resamples=1000, seed=1)
    assert (i.estimate, i.n_seeds, i.n_tasks) == (0.75, 2, 2) and 0.0 <= i.low <= 0.75 <= i.high <= 1.0
    again = hierarchical_bootstrap(cells, {"a": "r", "b": "r"}, ci_level=0.95, resamples=1000, seed=1)
    assert again == i
    with pytest.raises(ValueError, match="no results"):
        hierarchical_bootstrap({1: {}}, {}, ci_level=0.95, resamples=1000, seed=1)
    # Coverage of the true mean 0 where tasks differ much more than runs do: tasks drawn separately per seed would
    # shrink the interval by about sqrt(5) and cover far less.
    rng = random.Random(7)
    strata = {f"t{i}": f"r{i % 3}" for i in range(30)}
    hits = 0
    for trial in range(100):
        interval = hierarchical_bootstrap(_cells(5, 30, rng, 0.5), strata, ci_level=0.9, resamples=200, seed=trial)
        hits += interval.low <= 0.0 <= interval.high
    assert 80 <= hits <= 97


def test_tasks_are_resampled_within_their_repository() -> None:
    # the only variation is between repositories, which are fixed, so nothing can vary
    cells = {1: {"a1": 0.0, "a2": 0.0, "b1": 1.0, "b2": 1.0}}
    strata = {"a1": "a", "a2": "a", "b1": "b", "b2": "b"}
    i = hierarchical_bootstrap(cells, strata, ci_level=0.95, resamples=200, seed=1)
    assert (i.low, i.estimate, i.high) == (0.5, 0.5, 0.5)


def test_area_under_success_over_cost() -> None:
    curve = [(0.0, 0.2), (1.0, 0.6), (3.0, 1.0)]
    assert mean_success_over_cost(curve, 1.0) == pytest.approx(0.2)
    assert mean_success_over_cost(curve, 2.0) == pytest.approx((0.2 + 0.6) / 2)
    assert mean_success_over_cost(curve, 4.0) == pytest.approx((0.2 + 1.2 + 1.0) / 4)
    assert mean_success_over_cost([(0.0, 0.5), (0.0, 0.5)], 2.0) == pytest.approx(0.5)  # B0: no learning cost
    assert mean_success_over_cost(curve, 0.0) is None and mean_success_over_cost([], 1.0) is None


@pytest.mark.parametrize(("df", "critical"), [(1, 12.7062), (2, 4.30265), (3, 3.18245), (4, 2.77645), (7, 2.36462),
                                              (10, 2.22814), (30, 2.04227)])  # fmt: skip
def test_student_t_matches_the_published_table(df: int, critical: float) -> None:
    assert student_t_p(critical, df) == student_t_p(-critical, df) == pytest.approx(0.05, abs=1e-5)
    assert student_t_p(0.0, df) == pytest.approx(1.0) and student_t_p(1e9, df) < 1e-6


def test_the_test_over_runs_needs_more_than_one_and_ignores_the_number_of_tasks() -> None:
    assert runs_t_test([0.5]) is None and runs_t_test([]) is None
    assert runs_t_test([0.0, 0.0, 0.0]) == 1.0 and runs_t_test([0.1, 0.1]) == 0.0
    # mean 0.1, standard error 0.05: t = 2 with 2 degrees of freedom
    d = 0.05 * math.sqrt(3)
    assert runs_t_test([0.1 - d, 0.1, 0.1 + d]) == pytest.approx(student_t_p(2.0, 2))


def test_equal_arms_whose_runs_differ_by_luck_are_called_different_by_tasks_but_not_by_runs() -> None:
    """Why a significant result needs both tests: 5 seeds, 170 tasks, no true difference, runs that vary by luck."""
    rng = random.Random(5)
    by_tasks = by_runs = 0
    for trial in range(200):
        rows = []
        for _ in range(5):
            luck = rng.gauss(0.0, 0.08)  # of this pair of runs, on every task alike
            rows.append([luck + rng.gauss(0.0, 0.6) for _ in range(170)])
        means = [sum(col) / 5 for col in zip(*rows, strict=True)]
        by_tasks += paired_permutation(means, permutations=200, seed=trial) <= 0.05
        p = runs_t_test([sum(r) / 170 for r in rows])
        by_runs += p is not None and p <= 0.05
    assert by_tasks / 200 > 0.15 and by_runs / 200 < 0.10
