"""A synthetic contextual bandit with a known best arm per context (M7 exit criterion).

Every generation has one of five dominant failure categories; in each, one arm is worth ``gap`` more than the others.
Rewards are noisy and clipped to [-1, 1] like verified rewards. Regret is the known expected loss against the best
arm, so it is exact: no part of it is estimated from the noisy rewards. The learner's own history features are fed
back as they would be in a real run.
"""

from __future__ import annotations

import random

from evoloop.contracts.enums import FailureCategory, StrategyArm
from evoloop.contracts.experiment import SelectorConfig
from evoloop.meta.bandit import initial_state, select, update
from evoloop.meta.features import ArmHistory, CycleStats, build_context

BEST = {
    FailureCategory.PLANNING: StrategyArm.PLANNING_POLICY,
    FailureCategory.INCORRECT_MODIFICATION: StrategyArm.WORKFLOW,
    FailureCategory.TOOL_SELECTION: StrategyArm.TOOL_POLICY,
    FailureCategory.INEFFICIENT_WORKFLOW: StrategyArm.SKILL_EXTRACTION,
    FailureCategory.CONTEXT_RETRIEVAL: StrategyArm.RETRIEVAL_POLICY,  # seen by the policy as category.other
}


def regret_curve(
    selector: SelectorConfig, seed: int, rounds: int, *, gap: float = 0.4, noise: float = 0.1
) -> list[float]:
    """Regret of every round. Contexts and noise depend on ``seed`` only, so selectors are compared on equal terms."""
    env = random.Random(seed)
    state = initial_state(selector, seed=seed)
    history: dict[StrategyArm, ArmHistory] = {}
    regrets = []
    for g in range(rounds):
        category = env.choice(list(BEST))
        cycle = CycleStats(g, category, env.random(), env.uniform(5, 40), env.uniform(1, 5), env.randrange(10))
        eps = env.gauss(0.0, noise)
        context = build_context(state.features, cycle, history, selector.arms)
        arm = select(state, context, env.getrandbits(32), draws=0).arm
        expected = gap if arm is BEST[category] else 0.0
        regrets.append(gap - expected)
        reward = max(-1.0, min(1.0, expected - 0.1 + eps))
        state = update(state, context, arm, reward, f"rw-{g}")
        old = history.get(arm, ArmHistory())
        history[arm] = ArmHistory((*old.rewards, reward), (*old.costs_usd, 0.1), (*old.risks, 0.0))
    return regrets
