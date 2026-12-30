"""Design simulations for the M8 study (offline, free, reproducible): ``python scripts/simulate_study.py``.

Every number is a property of the *design* under stated assumptions, not a result about any agent. Five questions:

1. ``bandit``: how much does the meta-policy lose against uniform choice, by exploration level and run length?
2. ``gate``: how often does the promotion rule accept a candidate that is truly better (or only equal)?
3. ``false``: how often does each test call two arms different when they are equal on average?
4. ``power``: how often does it find a true difference?
5. ``cost``: what would a design cost at the prices measured so far?

Tasks have random difficulty (logit-normal), outcomes are independent coin flips given the difficulty, and a learning
run ends with an agent whose true success differs from its arm's mean by ``run_sd`` (the luck of its promotions).
"""

from __future__ import annotations

import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import NormalDist

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.bandit_support import BEST, regret_curve

from evoloop.contracts.enums import Decision, EvalStage, SelectorAlgorithm
from evoloop.contracts.experiment import PromotionRule, SelectorConfig
from evoloop.evaluation.gate import decide
from evoloop.evaluation.statistics import PairedOutcome, paired_statistics
from evoloop.metrics.inference import runs_t_test

ALPHA = 0.05
HOLM_WORST = ALPHA / 4
"""The bar the smallest of four primary p-values must pass."""
TASK_SD = 1.5
"""Spread of task difficulty on the logit scale: at a mean of 50%, two thirds of tasks lie between 18% and 82%."""


def logit(p: float) -> float:
    return math.log(p / (1 - p))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.asarray(1 / (1 + np.exp(-x)))


def shift_for(points: float, base: float) -> float:
    """Logit shift that raises the average success from ``base`` by ``points``, given the spread of difficulty."""
    d = np.random.default_rng(0).normal(0, TASK_SD, 20_000)

    def centre(target: float) -> float:
        lo, hi = -10.0, 10.0
        for _ in range(50):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if sigmoid(d + mid).mean() < target else (lo, mid)
        return lo

    return centre(base + points) - centre(base)


# ------------------------------------------------------------------ 1. the bandit


def bandit(job: tuple[str, float, float, float, int]) -> tuple[float, ...]:
    kind, variance, gap, noise, n_arms = job
    arms = tuple(SelectorConfig(algorithm=SelectorAlgorithm.UNIFORM).arms) if n_arms == 8 else tuple(BEST.values())
    selector = SelectorConfig(algorithm=SelectorAlgorithm(kind), prior_variance=variance, arms=arms)
    curves = np.array([regret_curve(selector, seed, 100, gap=gap, noise=noise) for seed in range(24)])
    return tuple(float(curves[:, :n].sum(axis=1).mean()) for n in (12, 30, 100))


def bandit_table() -> list[str]:
    worlds = [(0.4, 0.1), (0.1, 0.1)]
    variances = [1.0, 0.1, 0.01, 0.001]
    jobs = [("uniform", 1.0, g, s, a) for g, s in worlds for a in (8, 5)]
    jobs += [("lin_ts", v, g, s, a) for g, s in worlds for a in (8, 5) for v in variances]
    with ProcessPoolExecutor(3) as pool:
        regret = dict(zip(jobs, pool.map(bandit, jobs), strict=True))
    out = ["regret relative to uniform choice after 12 / 30 / 100 rewards (24 simulated runs each)"]
    for g, s in worlds:
        for a in (8, 5):
            base = regret["uniform", 1.0, g, s, a]
            for v in variances:
                r = [x / b for x, b in zip(regret["lin_ts", v, g, s, a], base, strict=True)]
                out.append(f"  best arm +{g:.1f}, reward noise {s:.1f}, {a} arms, prior_variance {v:<6}"
                           + " / ".join(f"{x:.2f}" for x in r))  # fmt: skip
    return out


# ------------------------------------------------------------------ 2. the promotion gate


def gate(job: tuple[int, int, float, float]) -> float:
    n, repeats, regressions, points = job
    rule = PromotionRule(confirm_repeats=repeats, max_regression_rate=regressions, bootstrap_resamples=1_000)
    rng = np.random.default_rng(1)
    delta, promoted, sims = shift_for(points, 0.45), 0, 250
    for i in range(sims):
        base = rng.normal(logit(0.45), TASK_SD, n)
        parent, child = rng.random((repeats, n)) < sigmoid(base), rng.random((repeats, n)) < sigmoid(base + delta)
        pairs = [
            PairedOutcome(str(t), r, bool(parent[r, t]), bool(child[r, t])) for r in range(repeats) for t in range(n)
        ]
        stats = paired_statistics(pairs, ci_level=rule.ci_level, resamples=300, seed=i)
        promoted += decide(EvalStage.CONFIRM, stats, 0, rule) is Decision.PROMOTE
    return promoted / sims


def gate_table() -> list[str]:
    gains = (0.0, 0.05, 0.10, 0.20)
    designs = [(80, 2, 0.10), (80, 2, 0.20), (80, 2, 1.0), (80, 4, 0.10), (80, 4, 0.20)]
    jobs = [(*d, g) for d in designs for g in gains]
    with ProcessPoolExecutor(3) as pool:
        rate = dict(zip(jobs, pool.map(gate, jobs), strict=True))
    out = ["share of candidates promoted at the confirm stage, by their true gain " + str([f"{g:+.0%}" for g in gains])]
    for d in designs:
        shown = "  ".join(f"{rate[(*d, g)]:4.0%}" for g in gains)
        out.append(f"  {d[0]} tasks x {d[1]} repeats, regression limit {d[2]:4.0%}:  {shown}")
    return out


# ------------------------------------------------------------------ 3 and 4. the primary contrasts


def contrast(seeds: int, tasks: int, points: float, run_sd: float, sims: int = 1_000) -> dict[str, float]:
    """Share of simulated studies in which each criterion calls the two arms different."""
    rng = np.random.default_rng(2)
    base = rng.normal(logit(0.45), TASK_SD, (sims, 1, tasks))
    per_point = shift_for(0.05, 0.45) / 0.05
    luck = rng.normal(0, run_sd * per_point, (2, sims, seeds, 1))
    old = rng.random((sims, seeds, tasks)) < sigmoid(base + luck[0])
    new = rng.random((sims, seeds, tasks)) < sigmoid(base + luck[1] + shift_for(points, 0.45))
    d = new.astype(float) - old
    means = d.mean(axis=1)
    # sign-flip test of the per-task means; at this many tasks it equals its normal approximation
    z = np.abs(means.sum(axis=1)) / np.sqrt((means**2).sum(axis=1))
    p = np.array([2 * (1 - NormalDist().cdf(float(v))) for v in z])
    draws = 400
    s_w = rng.multinomial(seeds, [1 / seeds] * seeds, draws) / seeds
    t_w = rng.multinomial(tasks, [1 / tasks] * tasks, draws) / tasks
    boot = np.einsum("bs,ist,bt->ib", s_w, d, t_w, optimize=True)
    lo, hi = np.quantile(boot, [ALPHA / 2, 1 - ALPHA / 2], axis=1)
    excludes = (lo > 0) | (hi < 0)
    run = d.mean(axis=2)
    by_run = np.array([runs_t_test(list(r)) for r in run])
    return {
        "over tasks": float((p <= ALPHA).mean()),
        "over runs": float((by_run <= ALPHA).mean()),
        "interval": float(excludes.mean()),
        "tasks and runs": float((np.maximum(p, by_run) <= ALPHA).mean()),
        "tasks and runs, Holm worst case": float((np.maximum(p, by_run) <= HOLM_WORST).mean()),
    }


def contrast_table() -> list[str]:
    out = ["share of studies that call the arms different (columns: " + ", ".join(contrast(3, 20, 0, 0.1, 10)) + ")"]
    for points in (0.0, 0.10, 0.15):
        for run_sd in (0.0, 0.03, 0.06):
            for seeds, tasks in ((3, 170), (5, 170), (8, 100), (10, 80)):
                r = contrast(seeds, tasks, points, run_sd)
                shown = "  ".join(f"{v:4.0%}" for v in r.values())
                out.append(f"  true {points:+.0%}, runs vary by {run_sd:.0%}, {seeds} seeds x {tasks} tasks:  {shown}")
    return out


# ------------------------------------------------------------------ 5. cost

USD_PER_RUN = (0.0018, 0.0054)
"""Measured on the easy pilot tasks (M4: 40 runs, $0.0733), and three times that as a guess for harder tasks."""
MINUTES_PER_RUN = 0.6
"""Measured in the same pilot, one run at a time."""


def learning_run(arm: str, generations: int, batch: int, tests: int, checkpoints: int, selection: int) -> int:
    """Agent runs of one learning run: one candidate per generation, half of them stopped at a 20-task screen."""
    if arm == "B0":
        return tests
    runs = generations * batch + checkpoints * tests
    if arm != "B1":
        runs += generations * 2 * 4  # skill trials: about four pairs per generation
    if arm in ("B3", "B4"):
        runs += generations * (2 * 20 + (2 * 2 * selection) // 2)
    return runs


def cost_table() -> list[str]:
    designs = {
        "all five arms, 5 seeds, 30 generations": (("B0", "B1", "B2", "B3", "B4"), 5, 30, 20, 170, 4, 80),
        "all five arms, 5 seeds, 12 generations": (("B0", "B1", "B2", "B3", "B4"), 5, 12, 20, 100, 3, 60),
        "B0, B2, 8 seeds, 8 generations": (("B0", "B2"), 8, 8, 15, 100, 2, 0),
        "B0, B2, 5 seeds, 6 generations": (("B0", "B2"), 5, 6, 15, 100, 2, 0),
    }
    out = ["agent runs, cost and hours (one run at a time) by design"]
    for name, (arms, seeds, *shape) in designs.items():
        runs = seeds * sum(learning_run(a, *shape) for a in arms)
        low, high = (runs * u for u in USD_PER_RUN)
        out.append(f"  {name}: {runs:,} runs, ${low:,.0f} to ${high:,.0f}, {runs * MINUTES_PER_RUN / 60:,.0f} hours")
    return out


if __name__ == "__main__":
    for table in (cost_table, contrast_table, gate_table, bandit_table):
        print("\n".join(table()), flush=True)
