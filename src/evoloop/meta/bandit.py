"""The REPO bandit (methodology section 6.3): pure functions from (state, context, seed) to a choice, and from
(state, choice, reward) to the next state.

Each arm has its own ridge regression (disjoint linear models): posterior mean ``A^-1 b`` and covariance
``prior_variance * A^-1``. Thompson sampling needs only the sampled *score* of each arm, and ``x . theta`` is normal
with mean ``x . A^-1 b`` and variance ``prior_variance * x . A^-1 x``, so one normal draw per arm is exact.

Every selector keeps the same statistics, whether or not it uses them, so the uniform control (B3) logs exactly what
the bandit (B4) logs. All arithmetic is plain Python floats in a fixed order: the same inputs give the same bits.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from evoloop.contracts.base import canonical_json, sha256_hex
from evoloop.contracts.enums import SelectorAlgorithm, StrategyArm
from evoloop.contracts.experiment import SelectorConfig
from evoloop.contracts.meta import ArmState, FeatureSpec, LearningContext, PolicyState
from evoloop.meta.features import design, dimension

PROPENSITY_DRAWS = 1_000


class PolicyError(ValueError):
    pass


@dataclass(frozen=True)
class Selection:
    arm: StrategyArm
    scores: dict[StrategyArm, float]
    propensities: dict[StrategyArm, float]
    rng_seed: int


def _arms(state: PolicyState) -> tuple[StrategyArm, ...]:
    """Fixed order: the outcome of a seed must not depend on how a mapping was built."""
    return tuple(a for a in StrategyArm if a in state.arms)


def initial_state(selector: SelectorConfig, *, seed: int, features: FeatureSpec | None = None) -> PolicyState:
    spec = features or FeatureSpec(name=selector.feature_spec)
    d = 1 if selector.algorithm is SelectorAlgorithm.NON_CONTEXTUAL_TS else dimension(spec)
    eye = tuple(tuple(selector.ridge if i == j else 0.0 for j in range(d)) for i in range(d))
    if selector.fixed_arm is not None and selector.fixed_arm not in selector.arms:
        raise PolicyError("the fixed arm is not one of the arms")
    arms = {a: ArmState(precision=eye, moment=(0.0,) * d) for a in StrategyArm if a in selector.arms}
    return PolicyState(selector=selector, features=spec, seed=seed, arms=arms)


def features_of(state: PolicyState, context: LearningContext, arm: StrategyArm) -> tuple[float, ...]:
    x = design(state.features, context, arm)
    return (1.0,) if state.selector.algorithm is SelectorAlgorithm.NON_CONTEXTUAL_TS else x


def _cholesky(a: Sequence[Sequence[float]]) -> list[list[float]]:
    n = len(a)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - sum(low[i][k] * low[j][k] for k in range(j))
            if i == j:
                if s <= 0.0:
                    raise PolicyError("precision matrix is not positive definite")
                low[i][i] = math.sqrt(s)
            else:
                low[i][j] = s / low[j][j]
    return low


def _forward(low: Sequence[Sequence[float]], b: Sequence[float]) -> list[float]:
    y: list[float] = []
    for i, row in enumerate(low):
        y.append((b[i] - sum(row[k] * y[k] for k in range(i))) / row[i])
    return y


def posterior(arm: ArmState, x: Sequence[float]) -> tuple[float, float]:
    """(mean of ``x . theta``, ``x . A^-1 x``) under the arm's ridge regression."""
    low = _cholesky(arm.precision)
    u, w = _forward(low, x), _forward(low, arm.moment)
    return sum(p * q for p, q in zip(u, w, strict=True)), sum(p * p for p in u)


def selection_seed(state: PolicyState, experiment_id: str, generation: int) -> int:
    """Fixed by what the policy has learned and the generation, so a choice cannot be redrawn until it looks better.
    The ids of the applied rewards are left out: they are random, and with them the same experiment run twice would
    choose differently after its first reward."""
    learned = state.model_dump(mode="json", exclude={"applied_rewards"})
    return int(sha256_hex(canonical_json([learned, experiment_id, generation]))[:13], 16)


def _best(scores: dict[StrategyArm, float]) -> list[StrategyArm]:
    top = max(scores.values())
    return [a for a, s in scores.items() if s == top]


def select(state: PolicyState, context: LearningContext, rng_seed: int, draws: int = PROPENSITY_DRAWS) -> Selection:
    arms = _arms(state)
    cfg = state.selector
    rng = random.Random(rng_seed)  # noqa: S311 - reproducible exploration, not security
    xs = {a: features_of(state, context, a) for a in arms}  # validates the context for every algorithm
    if cfg.algorithm in (SelectorAlgorithm.LIN_TS, SelectorAlgorithm.NON_CONTEXTUAL_TS):
        normals = {}
        for a in arms:
            mean, width = posterior(state.arms[a], xs[a])
            normals[a] = (mean, math.sqrt(cfg.prior_variance * width))

        def sample() -> dict[StrategyArm, float]:
            return {a: rng.gauss(m, s) for a, (m, s) in normals.items()}

        scores = sample()
        arm = _best(scores)[0]
        # The real draw is one of the draws, so the chosen arm's propensity is never 0.
        counts = dict.fromkeys(arms, 0)
        counts[arm] = 1
        for _ in range(draws):
            counts[_best(sample())[0]] += 1
        return Selection(arm, scores, {a: n / (draws + 1) for a, n in counts.items()}, rng_seed)
    if cfg.algorithm is SelectorAlgorithm.LIN_UCB:
        assert cfg.ucb_alpha is not None  # noqa: S101 - guaranteed by SelectorConfig
        scores = {}
        for a in arms:
            mean, width = posterior(state.arms[a], xs[a])
            scores[a] = mean + cfg.ucb_alpha * math.sqrt(width)
        support = _best(scores)
    elif cfg.algorithm is SelectorAlgorithm.FIXED_ARM:
        assert cfg.fixed_arm is not None  # noqa: S101 - guaranteed by SelectorConfig
        scores, support = dict.fromkeys(arms, 0.0), [cfg.fixed_arm]
    else:
        scores, support = dict.fromkeys(arms, 0.0), list(arms)
    arm = support[rng.randrange(len(support))]
    return Selection(arm, scores, {a: 1 / len(support) if a in support else 0.0 for a in arms}, rng_seed)


def update(
    state: PolicyState, context: LearningContext, arm: StrategyArm, reward: float, reward_id: str
) -> PolicyState:
    """``A += x x^T``, ``b += r x`` for the chosen arm. ``state`` itself is never changed."""
    if arm not in state.arms:
        raise PolicyError(f"the policy has no arm {arm.value}")
    if reward_id in state.applied_rewards:
        raise PolicyError(f"reward {reward_id} is already applied")
    if not -1.0 <= reward <= 1.0:
        raise PolicyError("rewards lie in [-1, 1]")
    x = features_of(state, context, arm)
    old = state.arms[arm]
    new = ArmState(
        precision=tuple(
            tuple(v + xi * xj for v, xj in zip(row, x, strict=True)) for row, xi in zip(old.precision, x, strict=True)
        ),
        moment=tuple(m + reward * xi for m, xi in zip(old.moment, x, strict=True)),
        updates=old.updates + 1,
    )
    return PolicyState(
        selector=state.selector,
        features=state.features,
        seed=state.seed,
        arms={**state.arms, arm: new},
        applied_rewards=(*state.applied_rewards, reward_id),
    )
