"""One REPO cycle on scripted candidates (M7): policy, choice, candidates, paired evaluation, reward, update."""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.contracts.candidate import Candidate
from evoloop.contracts.enums import FailureCategory, SelectorAlgorithm, StrategyArm
from evoloop.contracts.experiment import RewardConfig, SelectorConfig
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.meta import FeatureSpec, LearningContext, StrategyChoice
from evoloop.contracts.protocols import ArtifactStore
from evoloop.evaluation.reward_store import RewardIssuer
from evoloop.meta.features import CycleStats, build_context
from evoloop.meta.policy import PolicyStore, RepoPolicy
from evoloop.registry.store import PostgresRegistry
from evoloop.trajectory.artifacts import InMemoryArtifactStore
from tests.evaluation_support import BAD, V0, archive_candidate, evaluator

ARM = StrategyArm.PLANNING_POLICY  # the scripted proposals edit the system instructions
LIN_TS = SelectorConfig(algorithm=SelectorAlgorithm.LIN_TS)
REWARD = RewardConfig(reference_cost_usd=0.5)
GENERATION_COST = 0.05


def context(generation: int = 0, category: FailureCategory = FailureCategory.PLANNING) -> LearningContext:
    return build_context(FeatureSpec(), CycleStats(generation, category, 0.5, 9.0, 2.0, 3), {}, tuple(StrategyArm))


def seed_choosing(family: str, selector: SelectorConfig = LIN_TS, arm: StrategyArm = ARM) -> int:
    """A policy seed whose first choice (generation 0) is ``arm``."""
    return next(s for s in range(500) if RepoPolicy.initial(family, selector, seed=s).select(context(), 0).arm is arm)


async def archive_for(
    learner: AsyncEngine, choice: StrategyChoice, markers: Sequence[str], parent: HarnessBundle = V0
) -> list[Candidate]:
    return [
        await archive_candidate(
            learner,
            marker,
            parent,
            scope=choice.experiment_id,
            choice_id=choice.choice_id,
            generation_cost_usd=GENERATION_COST,
        )
        for marker in markers
    ]


async def populate_policy(engine: AsyncEngine, agent: str, family: str = "exp-policy") -> PolicyStore:
    """One complete cycle, as the owner: a row in every M7 table."""
    blobs: ArtifactStore = InMemoryArtifactStore()
    store = PolicyStore(engine, blobs)
    await store.initialize(family, LIN_TS, seed=seed_choosing(family))
    await PostgresRegistry(engine).initialize(family, agent, V0.content_hash(), "start")
    choice = await store.choose(family, context(), 0)
    (candidate,) = await archive_for(engine, choice, [BAD])
    await evaluator(engine, agent, experiment_id=family).evaluate(candidate.candidate_id)
    reward = await RewardIssuer(engine, REWARD).issue(choice.choice_id)
    assert reward is not None
    await store.learn(reward)
    return store
