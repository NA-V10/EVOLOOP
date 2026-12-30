"""The REPO bandit core: posterior arithmetic, selection, propensities, updates, and the synthetic-environment test."""

from __future__ import annotations

import math
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from statistics import NormalDist

import numpy as np
import pytest
from pydantic import ValidationError

from evoloop.contracts.enums import FailureCategory, SelectorAlgorithm, StrategyArm
from evoloop.contracts.experiment import SelectorConfig
from evoloop.contracts.meta import ArmState, FeatureSpec, LearningContext, PolicyState
from evoloop.meta.bandit import PolicyError, features_of, initial_state, posterior, select, selection_seed, update
from evoloop.meta.features import CycleStats, build_context
from tests.bandit_support import regret_curve

A, B = StrategyArm.PLANNING_POLICY, StrategyArm.WORKFLOW
TS = SelectorConfig(algorithm=SelectorAlgorithm.LIN_TS)
UNIFORM = SelectorConfig(algorithm=SelectorAlgorithm.UNIFORM)
ALL = [
    TS,
    UNIFORM,
    SelectorConfig(algorithm=SelectorAlgorithm.LIN_UCB, ucb_alpha=0.5),
    SelectorConfig(algorithm=SelectorAlgorithm.NON_CONTEXTUAL_TS),
    SelectorConfig(algorithm=SelectorAlgorithm.FIXED_ARM, fixed_arm=B),
]


def context(category: FailureCategory = FailureCategory.PLANNING, recurrence: float = 0.5) -> LearningContext:
    cycle = CycleStats(3, category, recurrence, 12.0, 2.0, 4)
    return build_context(FeatureSpec(), cycle, {}, tuple(StrategyArm))


def trained(selector: SelectorConfig, rounds: int = 30, seed: int = 5) -> PolicyState:
    rng = random.Random(seed)
    state = initial_state(selector, seed=seed)
    for i in range(rounds):
        ctx = context(rng.choice(list(FailureCategory)), rng.random())
        state = update(state, ctx, rng.choice(selector.arms), rng.uniform(-1, 1), f"rw-{i}")
    return state


def test_posterior_matches_an_independent_linear_algebra_solution() -> None:
    state = trained(TS, 60)
    ctx = context(FailureCategory.TOOL_SELECTION, 0.3)
    for arm, model in state.arms.items():
        assert model.updates > 0
        x = np.array(features_of(state, ctx, arm))
        precision = np.array(model.precision)
        mean, width = posterior(model, tuple(x))
        assert mean == pytest.approx(float(x @ np.linalg.solve(precision, np.array(model.moment))), abs=1e-12)
        assert width == pytest.approx(float(x @ np.linalg.solve(precision, x)), abs=1e-12)


def test_update_is_the_ridge_recursion_and_never_mutates() -> None:
    ridge = SelectorConfig(algorithm=SelectorAlgorithm.LIN_TS, ridge=2.0)
    start = initial_state(ridge, seed=1)
    before = start.content_hash()
    ctx = context()
    x = np.array(features_of(start, ctx, A))
    state = update(update(start, ctx, A, 0.5, "rw-1"), ctx, A, -0.25, "rw-2")
    assert np.allclose(np.array(state.arms[A].precision), 2.0 * np.eye(len(x)) + 2 * np.outer(x, x), atol=1e-15)
    assert np.allclose(np.array(state.arms[A].moment), 0.25 * x, atol=1e-15)
    assert state.arms[B] == start.arms[B] and state.arms[A].updates == 2
    assert state.applied_rewards == ("rw-1", "rw-2") and start.content_hash() == before


def test_updates_refuse_what_would_corrupt_the_policy() -> None:
    state = update(initial_state(TS, seed=1), context(), A, 0.5, "rw-1")
    with pytest.raises(PolicyError, match="already applied"):
        update(state, context(), B, 0.5, "rw-1")
    for bad in (1.5, -1.01, math.nan):
        with pytest.raises(PolicyError, match=r"\[-1, 1\]"):
            update(state, context(), A, bad, "rw-2")
    narrow = SelectorConfig(algorithm=SelectorAlgorithm.LIN_TS, arms=(A, B))
    with pytest.raises(PolicyError, match="no arm"):
        update(initial_state(narrow, seed=1), context(), StrategyArm.TOOL_POLICY, 0.1, "rw-1")
    with pytest.raises(PolicyError, match="fixed arm"):
        initial_state(SelectorConfig(algorithm="fixed_arm", fixed_arm=A, arms=(B,)), seed=1)


@pytest.mark.parametrize("selector", ALL, ids=lambda s: s.algorithm.value)
def test_selection_is_reproducible_and_its_propensities_are_a_distribution(selector: SelectorConfig) -> None:
    state = trained(selector)
    ctx = context()
    one = select(state, ctx, 11)
    # the same bits after a round trip through storage, whatever order the arms come back in
    shuffled = state.model_dump(mode="json")
    shuffled["arms"] = dict(reversed(shuffled["arms"].items()))
    again = PolicyState.model_validate(shuffled)
    assert again.content_hash() == state.content_hash() and select(again, ctx, 11) == one
    assert math.fsum(one.propensities.values()) == pytest.approx(1.0, abs=1e-12)
    assert one.propensities[one.arm] > 0 and set(one.scores) == set(one.propensities) == set(StrategyArm)


def test_thompson_propensity_matches_the_exact_probability() -> None:
    two = SelectorConfig(algorithm=SelectorAlgorithm.NON_CONTEXTUAL_TS, arms=(A, B), prior_variance=0.5)
    state = initial_state(two, seed=1)
    for i in range(4):
        state = update(state, context(), A, 0.4, f"rw-{i}")
    # A ~ N(4 * 0.4 / 5, 0.5 / 5), B ~ N(0, 0.5)
    exact = NormalDist().cdf(0.32 / math.sqrt(0.1 + 0.5))
    chosen = select(state, context(), 3, draws=20_000)
    assert chosen.propensities[A] == pytest.approx(exact, abs=0.015)
    picks = Counter(select(state, context(), s, draws=0).arm for s in range(4_000))
    assert picks[A] / 4_000 == pytest.approx(exact, abs=0.03)


def test_ucb_scores_and_ties() -> None:
    ucb = SelectorConfig(algorithm=SelectorAlgorithm.LIN_UCB, ucb_alpha=0.5)
    fresh = initial_state(ucb, seed=1)
    tie = select(fresh, context(), 1)  # nothing learned: every arm has the same bound
    assert set(tie.propensities.values()) == {1 / 7}
    assert len({select(fresh, context(), s).arm for s in range(100)}) == 7
    state = update(fresh, context(), A, 1.0, "rw-1")
    mean, width = posterior(state.arms[A], features_of(state, context(), A))
    chosen = select(state, context(), 1)
    assert chosen.scores[A] == mean + 0.5 * math.sqrt(width)
    assert chosen.arm is A and chosen.propensities[A] == 1.0
    assert select(update(fresh, context(), A, -1.0, "rw-1"), context(), 1).propensities[A] == 0.0


def test_controls_ignore_what_was_learned() -> None:
    state = initial_state(UNIFORM, seed=1)
    for i in range(20):
        state = update(state, context(), A, 1.0, f"rw-{i}")
    picks = Counter(select(state, context(), s).arm for s in range(3_500))
    assert set(picks) == set(StrategyArm) and all(400 < n < 600 for n in picks.values())
    assert select(state, context(), 1).propensities[A] == 1 / 7
    fixed = select(trained(ALL[-1]), context(), 9)
    assert fixed.arm is B and fixed.propensities[B] == 1.0 and fixed.propensities[A] == 0.0
    # the non-contextual ablation sees no features: another context changes nothing
    plain = trained(ALL[3])
    assert select(plain, context(), 4) == select(plain, context(FailureCategory.RECOVERY, 0.9), 4)
    assert select(trained(TS), context(), 4).scores != select(trained(TS), context(FailureCategory.RECOVERY), 4).scores


def test_the_seed_is_fixed_by_state_experiment_and_generation() -> None:
    state = initial_state(TS, seed=1)
    seeds = {
        selection_seed(state, "exp", 0),
        selection_seed(state, "exp", 1),
        selection_seed(state, "other", 0),
        selection_seed(initial_state(TS, seed=2), "exp", 0),
        selection_seed(update(state, context(), A, 0.1, "rw-1"), "exp", 0),
    }
    assert len(seeds) == 5 and selection_seed(state, "exp", 0) in seeds and max(seeds) < 2**53
    # reward ids are random: a repeated experiment with the same rewards must make the same choices
    again = [selection_seed(update(state, context(), A, 0.1, rid), "exp", 1) for rid in ("rw-1", "rw-2")]
    assert again[0] == again[1]


def test_policy_state_refuses_inconsistent_checkpoints() -> None:
    good = trained(TS, 3).model_dump(mode="json")
    bad: list[dict[str, object]] = [
        {"applied_rewards": ["rw-0", "rw-1"]},
        {"applied_rewards": ["rw-0", "rw-0", "rw-1"]},
        {"arms": {k: v for k, v in good["arms"].items() if k != A.value}},
        {"features": {**good["features"], "name": "other"}},
    ]
    for change in bad:
        with pytest.raises(ValidationError):
            PolicyState.model_validate(good | change)
    with pytest.raises(ValidationError, match="symmetric"):
        ArmState(precision=((1.0, 0.5), (0.4, 1.0)), moment=(0.0, 0.0))
    with pytest.raises(ValidationError, match="square"):
        ArmState(precision=((1.0, 0.0),), moment=(0.0, 0.0))


def _curve(job: tuple[SelectorConfig, int]) -> list[float]:
    return regret_curve(job[0], job[1], 300)


def test_lin_ts_regret_is_below_uniform_on_a_known_environment() -> None:
    """M7 exit criterion: a synthetic environment with a known best arm per context."""
    seeds = range(6)
    tuned = SelectorConfig(algorithm=SelectorAlgorithm.LIN_TS, prior_variance=0.01)
    jobs = [(s, seed) for s in (UNIFORM, TS, tuned) for seed in seeds]
    with ProcessPoolExecutor(3) as pool:
        curves = list(pool.map(_curve, jobs))
    uniform, default, scaled = curves[:6], curves[6:12], curves[12:]
    for u, d, s in zip(uniform, default, scaled, strict=True):
        assert sum(d) < sum(u)  # every seed, with the example config's prior variance
        assert sum(s) < 0.5 * sum(u)  # and by a wide margin when it matches the reward scale
        assert sum(s[-100:]) < 0.25 * sum(u[-100:])  # it has learned the mapping, not just one good arm
