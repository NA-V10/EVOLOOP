"""Issues and stores verified rewards (methodology section 6.4, ADR-026).

:meth:`RewardIssuer.issue` is the only way a strategy choice gets a reward. It runs in the evaluation plane, reads the
choice's candidates and their sealed comparisons, and writes ``core.verified_rewards``; the database recomputes the
reward from the same comparisons. The learner can read the result (:func:`load_choice_reward`) but not the evidence.
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.contracts.base import canonical_json
from evoloop.contracts.evaluation import EvaluationComparison, VerifiedReward
from evoloop.contracts.experiment import RewardConfig
from evoloop.db.sealed_tables import evaluation_comparisons
from evoloop.db.tables import candidates, verified_rewards
from evoloop.evaluation.reward import RewardInputError, issue_reward, load_reward


async def load_choice_reward(engine: AsyncEngine, choice_id: str) -> VerifiedReward | None:
    async with engine.connect() as conn:
        payload = (
            await conn.execute(sa.select(verified_rewards.c.payload).where(verified_rewards.c.choice_id == choice_id))
        ).scalar_one_or_none()
    return None if payload is None else load_reward(canonical_json(payload))


class RewardIssuer:
    def __init__(self, engine: AsyncEngine, config: RewardConfig) -> None:
        self.engine = engine
        """Connected as the evaluation role."""
        self.config = config

    async def issue(self, choice_id: str) -> VerifiedReward | None:
        """The choice's reward: the stored one if it was already issued. None if none of its candidates was
        evaluated: a reward comes only from comparisons, never from their absence. Raises (database error EV002) while
        a candidate can still be evaluated."""
        stored = await load_choice_reward(self.engine, choice_id)
        if stored is not None:
            return stored
        async with self.engine.begin() as conn:
            costs = {
                str(r.id): r.generation_cost_usd
                for r in await conn.execute(
                    sa.select(candidates.c.id, candidates.c.generation_cost_usd).where(
                        candidates.c.choice_id == choice_id
                    )
                )
            }
            if any(c is None for c in costs.values()):
                raise RewardInputError(f"choice {choice_id} has a candidate without a measured generation cost")
            payloads = (
                await conn.execute(
                    sa.select(evaluation_comparisons.c.payload).where(evaluation_comparisons.c.candidate_id.in_(costs))
                )
            ).scalars()
            comparisons = [EvaluationComparison.model_validate(p) for p in payloads]
            if not comparisons:
                return None
            reward = issue_reward(choice_id, comparisons, costs, self.config)
            await conn.execute(
                sa.insert(verified_rewards).values(
                    id=reward.reward_id,
                    choice_id=reward.choice_id,
                    comparison_ids=list(reward.comparison_ids),
                    reward=reward.reward,
                    cost_usd=reward.cost_usd,
                    config=self.config.model_dump(mode="json"),
                    payload=reward.model_dump(mode="json"),
                )
            )
        return reward
