"""M7 on Postgres: a REPO cycle end to end, rewards only from comparisons, exact policy rollback, and refusals.

The learner role does the learning, the evaluation role evaluates and rewards, and the operator rolls back.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.analysis.store import ExperienceStore
from evoloop.cli import main
from evoloop.contracts.enums import (
    CandidateStatus,
    Decision,
    FailureCategory,
    HypothesisStatus,
    PolicyChangeKind,
    RewardAggregate,
    SelectorAlgorithm,
    StrategyArm,
)
from evoloop.contracts.evaluation import VerifiedReward
from evoloop.contracts.experiment import RewardConfig, SelectorConfig
from evoloop.contracts.ids import new_id
from evoloop.contracts.meta import FeatureSpec, StrategyChoice
from evoloop.db.engine import make_engine
from evoloop.db.settings import EVAL_ROLE, LEARNER_ROLE, DbSettings
from evoloop.db.tables import IMMUTABLE_TABLES, learning_policies, strategy_choices, verified_rewards
from evoloop.evaluation.reward import candidate_reward
from evoloop.evaluation.reward_store import RewardIssuer, load_choice_reward
from evoloop.meta.bandit import PolicyError
from evoloop.meta.features import FeatureError
from evoloop.meta.history import ImprovementHistory
from evoloop.meta.policy import PolicyStore
from evoloop.registry.store import PostgresRegistry
from evoloop.trajectory.artifacts import InMemoryArtifactStore, LocalArtifactStore
from evoloop.trajectory.store import TrajectoryStore
from tests.db_samples import populate_memory, register_basics, sample_trajectory, tracking_store
from tests.evaluation_support import BAD, GOOD, MIXED, UNSAFE, V0, archive_candidate, evaluator
from tests.integration.test_db_cli import use_db
from tests.integration.test_db_integrity import expect_error, sqlstate
from tests.pg_support import requires_postgres
from tests.policy_support import ARM, GENERATION_COST, LIN_TS, REWARD, archive_for, context, seed_choosing

pytestmark = requires_postgres
EXP = "exp-m7"


class World:
    def __init__(self, owner: AsyncEngine, learner: AsyncEngine, evaluator_engine: AsyncEngine, agent: str) -> None:
        self.owner, self.learner, self.eval, self.agent = owner, learner, evaluator_engine, agent
        self.blobs = InMemoryArtifactStore()
        self.store = PolicyStore(learner, self.blobs)
        self.issuer = RewardIssuer(evaluator_engine, REWARD)

    async def start(self, selector: SelectorConfig = LIN_TS) -> StrategyChoice:
        await self.store.initialize(EXP, selector, seed=seed_choosing(EXP, selector))
        choice = await self.store.choose(EXP, context(), 0)
        assert choice.arm is ARM
        return choice

    async def evaluate(self, candidate_id: str) -> Any:
        return await evaluator(self.eval, self.agent, experiment_id=EXP).evaluate(candidate_id)


def run(pg_db: DbSettings, body: Callable[[World], Awaitable[None]]) -> None:
    async def go() -> None:
        owner = make_engine(pg_db)
        learner = make_engine(pg_db, assume_role=LEARNER_ROLE)
        evaluator_engine = make_engine(pg_db, assume_role=EVAL_ROLE)
        try:
            await register_basics(owner)
            agent = await PostgresRegistry(owner).ensure_agent("m7-agent")
            await PostgresRegistry(evaluator_engine).initialize(EXP, agent, V0.content_hash(), "the initial agent")
            await body(World(owner, learner, evaluator_engine, agent))
        finally:
            for e in (owner, learner, evaluator_engine):
                await e.dispose()

    asyncio.run(go())


async def refused(
    engine: AsyncEngine, table: sa.Table, values: dict[str, Any], match: str, state: str = "EV002"
) -> None:
    with pytest.raises(DBAPIError) as info:
        async with engine.begin() as conn:
            await conn.execute(sa.insert(table).values(**values))
    assert sqlstate(info.value) == state and match in str(info.value), info.value


def reward_row(true: VerifiedReward, config: RewardConfig = REWARD, **changes: Any) -> dict[str, Any]:
    """The row of ``true``, with changes applied consistently to the columns and the payload."""
    payload = true.model_dump(mode="json")
    payload |= {k: v for k, v in changes.items() if k in payload}
    if "reward" in changes:
        payload["components"] = payload["components"] | {"clipped": changes["reward"]}
    return {
        "id": payload["reward_id"],
        "choice_id": payload["choice_id"],
        "comparison_ids": payload["comparison_ids"],
        "reward": payload["reward"],
        "cost_usd": payload["cost_usd"],
        "config": config.model_dump(mode="json"),
        "payload": payload,
    }


def test_a_cycle_learns_and_rollback_restores_the_policy_exactly(pg_db: DbSettings) -> None:
    async def body(w: World) -> None:
        choice = await w.start()
        assert await w.store.choose(EXP, context(category=FailureCategory.RECOVERY), 0) == choice  # no second draw
        first = await w.store.load(EXP)
        checkpoint = w.blobs.get(first.record.state_hash)

        good, sibling = await archive_for(w.learner, choice, [GOOD, MIXED])
        with pytest.raises(DBAPIError, match="still has candidates"):
            await _forced_issue(w, choice, good.candidate_id)
        outcome = await w.evaluate(good.candidate_id)
        assert outcome.decision is Decision.PROMOTE
        # the sibling's parent is no longer active, so it can never be evaluated and does not hold the reward up
        reward = await w.issuer.issue(choice.choice_id)
        assert reward is not None and await w.issuer.issue(choice.choice_id) == reward
        assert set(reward.comparison_ids) == {c.comparison_id for c in outcome.comparisons}
        expected = candidate_reward(outcome.comparisons, GENERATION_COST, REWARD)
        assert reward.components == expected and reward.reward == expected.clipped > 0.4
        assert reward.cost_usd == pytest.approx(2 * GENERATION_COST + sum(c.cost_usd for c in outcome.comparisons))

        # the learner reads the reward but none of its evidence, and learns from it once
        assert await load_choice_reward(w.learner, choice.choice_id) == reward
        await expect_error(w.learner, "SELECT count(*) FROM sealed.evaluation_comparisons", "42501")
        second = await w.store.learn(reward)
        assert second.record.version == 2 and second.record.reward_id == reward.reward_id
        assert second.state.arms[ARM].updates == 1 and second.record.state_hash != first.record.state_hash
        with pytest.raises(PolicyError, match="already applied"):
            await w.store.learn(reward)

        (episode,) = await ImprovementHistory(w.learner).episodes(EXP)
        assert (episode.choice_id, episode.arm, episode.reward) == (choice.choice_id, ARM, reward.reward)
        assert episode.promoted_candidate_id == good.candidate_id
        assert set(episode.candidate_ids) == {good.candidate_id, sibling.candidate_id}
        arms = await ImprovementHistory(w.learner).arms(EXP)
        assert arms[ARM].rewards == (reward.reward,) and arms[ARM].risks == (0.5, 0.5)
        assert arms[StrategyArm.WORKFLOW].rewards == ()

        # once rewarded, the choice is closed
        with pytest.raises(DBAPIError, match="already issued"):
            await archive_for(w.learner, choice, [BAD])

        # rollback: the same bits, the same behaviour, and nothing rewritten
        operator = PolicyStore(w.owner, w.blobs)
        restored = await operator.rollback(EXP, 1, "the reward came from a broken run")
        assert restored.record.version == 3 and restored.record.kind is PolicyChangeKind.ROLLBACK
        current = await w.store.load(EXP)
        assert current.record == restored.record and current.state == first.state
        assert current.record.state_hash == first.record.state_hash
        assert w.blobs.get(current.record.state_hash) == checkpoint == current.state.canonical_json().encode()
        a, b = first.select(context(5), 5), current.select(context(5), 5)
        assert (a.arm, a.arm_scores, a.arm_propensities, a.rng_seed) == (
            b.arm,
            b.arm_scores,
            b.arm_propensities,
            b.rng_seed,
        )
        assert [r.version for r in await w.store.history(EXP)] == [1, 2, 3]
        # the restored state has not seen the reward, so it can be applied again, and gives version 2's exact state
        fourth = await w.store.learn(reward)
        assert fourth.record.state_hash == second.record.state_hash
        assert await w.store.verify(EXP) == 4
        async with w.owner.connect() as conn:
            log = (
                await conn.execute(
                    sa.text(
                        "SELECT action, actor FROM audit.audit_log WHERE entity_type = 'learning_policy' ORDER BY id"
                    )
                )
            ).all()
        assert [r.action for r in log] == ["policy.initial", "policy.update", "policy.rollback", "policy.update"]
        assert log[0].actor == LEARNER_ROLE != log[2].actor

    run(pg_db, body)


async def _forced_issue(w: World, choice: StrategyChoice, candidate_id: str) -> None:
    """A reward for a choice whose candidate is still waiting for evaluation."""
    reward = VerifiedReward.model_validate(
        {
            "reward_id": "rw-early",
            "choice_id": choice.choice_id,
            "comparison_ids": [candidate_id],
            "reward": 0.0,
            "components": dict.fromkeys(
                ("delta_p", "cost_term", "regression_term", "safety_term", "raw", "clipped"), 0.0
            ),
            "cost_usd": 0.0,
        },
        context=_issuer_context(),
    )
    async with w.eval.begin() as conn:
        await conn.execute(sa.insert(verified_rewards).values(**reward_row(reward)))


def _issuer_context() -> dict[str, object]:
    from evoloop.evaluation import reward

    return dict(reward._CONTEXT)


@pytest.mark.parametrize("aggregate", list(RewardAggregate))
def test_the_database_recomputes_rewards(pg_db: DbSettings, aggregate: RewardAggregate) -> None:
    async def body(w: World) -> None:
        config = REWARD.model_copy(update={"aggregate": aggregate})
        issuer = RewardIssuer(w.eval, config)
        choice = await w.start()
        bad, unsafe, good = await archive_for(w.learner, choice, [BAD, UNSAFE, GOOD])
        outcomes = [await w.evaluate(c.candidate_id) for c in (bad, unsafe, good)]
        parts = [candidate_reward(o.comparisons, GENERATION_COST, config) for o in outcomes]
        assert parts[1].clipped == -1.0

        # the true reward, computed but not yet stored
        saved: list[VerifiedReward] = []
        async with w.eval.connect() as conn:
            await conn.begin()
            real = await issuer.issue(choice.choice_id)
            assert real is not None
            saved.append(real)
        reward = saved[0]
        rewards = [p.clipped for p in parts]
        want = max(rewards) if aggregate is RewardAggregate.MAX else sum(rewards) / 3
        assert reward.reward == pytest.approx(want)
        assert await w.issuer.issue(choice.choice_id) == reward

    run(pg_db, body)


def test_the_database_refuses_forged_rewards(pg_db: DbSettings) -> None:
    async def body(w: World) -> None:
        choice = await w.start()
        bad, good = await archive_for(w.learner, choice, [BAD, GOOD])
        outcomes = [await w.evaluate(c.candidate_id) for c in (bad, good)]
        comparisons = [c for o in outcomes for c in o.comparisons]
        from evoloop.evaluation.reward import issue_reward

        costs = {c.candidate_id: GENERATION_COST for c in (bad, good)}
        reward = issue_reward(choice.choice_id, comparisons, costs, REWARD)

        async def forged(match: str, engine: AsyncEngine = w.eval, state: str = "EV002", **changes: Any) -> None:
            await refused(engine, verified_rewards, reward_row(reward, **changes), match, state)

        await forged("", engine=w.learner, state="42501")
        async with w.owner.begin() as conn:
            await conn.execute(sa.text(f"GRANT INSERT ON core.verified_rewards TO {LEARNER_ROLE}"))
        await forged("the learner cannot issue rewards", engine=w.learner, state="EV001")
        await forged("does not follow from its comparisons", reward=0.9)
        for part in ("delta_p", "cost_term", "regression_term", "safety_term", "raw"):
            components = reward.components.model_dump(mode="json")
            await forged("does not follow", components=components | {part: components[part] + 0.001})
        await forged("misstates the cost", cost_usd=0.0)
        await forged("must cite every comparison", comparison_ids=[c.comparison_id for c in outcomes[1].comparisons])
        await forged("must cite every comparison", comparison_ids=[*reward.comparison_ids, new_id()])
        await forged("must cite every comparison", comparison_ids=[])
        await forged("does not follow", config=RewardConfig(lambda_cost=0.0, reference_cost_usd=0.5))
        for column, value in (("reward", 0.1), ("cost_usd", reward.cost_usd + 1e-12)):
            row = reward_row(reward) | {column: value}
            await refused(w.eval, verified_rewards, row, "" if column == "reward" else "payload does not match")
        await refused(
            w.eval, verified_rewards, reward_row(reward) | {"actor": "somebody"}, "stamped with its own actor"
        )
        assert await w.issuer.issue(choice.choice_id) == reward

        # one reward per choice; the definition is frozen for the experiment; no evaluation after the reward
        await refused(w.eval, verified_rewards, reward_row(reward, reward_id="rw-other"), "", "23505")
        next_choice = await w.store.choose(EXP, context(1), 1)
        other = reward_row(reward, RewardConfig(lambda_cost=0.5), choice_id=next_choice.choice_id, reward_id="rw-2")
        await refused(w.eval, verified_rewards, other, "is frozen")

    run(pg_db, body)


def test_a_rewarded_choice_cannot_resume_evaluation(pg_db: DbSettings) -> None:
    async def body(w: World) -> None:
        choice = await w.start()
        good, stale = await archive_for(w.learner, choice, [GOOD, MIXED])
        await w.evaluate(good.candidate_id)
        assert await w.issuer.issue(choice.choice_id) is not None
        # rolling the agent back makes the stale sibling's parent active again
        await PostgresRegistry(w.owner).rollback(EXP, w.agent, "test")
        with pytest.raises(DBAPIError, match="already issued"):
            await w.evaluate(stale.candidate_id)

    run(pg_db, body)


def test_no_comparison_no_reward(pg_db: DbSettings) -> None:
    async def body(w: World) -> None:
        choice = await w.start()
        assert await w.issuer.issue(choice.choice_id) is None  # no candidates at all
        (episode,) = await ImprovementHistory(w.learner).episodes(EXP)
        assert episode.reward is None and episode.candidate_ids == () and episode.cost_usd is None

    run(pg_db, body)


def test_candidates_must_match_their_choice(pg_db: DbSettings) -> None:
    async def body(w: World) -> None:
        choice = await w.start()
        ok = {"scope": EXP, "choice_id": choice.choice_id, "generation_cost_usd": 0.1}
        for change, match in (
            ({"choice_id": new_id()}, "existing choice"),
            ({"scope": "another-experiment"}, "existing choice"),
            ({"scope": None}, "existing choice"),
            ({"generation_cost_usd": None}, "measured generation cost"),
        ):
            with pytest.raises(DBAPIError, match=match):
                await archive_candidate(w.learner, GOOD, **(ok | change))
        for g in range(1, 40):  # a choice of another arm
            other = await w.store.choose(EXP, context(g), g)
            if other.arm is not ARM:
                break
        with pytest.raises(DBAPIError, match="existing choice"):
            await archive_candidate(w.learner, GOOD, **(ok | {"choice_id": other.choice_id}))
        c = await archive_candidate(w.learner, GOOD, **ok)
        assert c.status is CandidateStatus.PROPOSED and c.generation_cost_usd == 0.1
        row = "SELECT id, scope, choice_id, parent_version_hash, child_version_hash, strategy, risk_level,"
        with pytest.raises(DBAPIError, match="does not match its choice or cost"):
            async with w.learner.begin() as conn:
                await conn.execute(
                    sa.text(
                        "INSERT INTO core.candidates (id, scope, choice_id, parent_version_hash, child_version_hash,"
                        " strategy, risk_level, approval_state, status, git_commit, created_by, payload,"
                        f" generation_cost_usd) {row} approval_state, status, git_commit, created_by, payload, 0.0"
                        f" FROM core.candidates WHERE id = '{c.candidate_id}'"
                    )
                )

    run(pg_db, body)


def test_the_database_guards_the_policy_chain(pg_db: DbSettings) -> None:
    async def body(w: World) -> None:
        choice = await w.start()
        (bad,) = await archive_for(w.learner, choice, [BAD])
        await w.evaluate(bad.candidate_id)
        reward = await w.issuer.issue(choice.choice_id)
        assert reward is not None and reward.reward < 0
        v1 = await w.store.load(EXP)
        v2 = await w.store.learn(reward)

        def row(**changes: Any) -> dict[str, Any]:
            """Version 3 as another update, with changes applied to the columns and the payload."""
            payload = v2.record.model_dump(mode="json") | {
                "policy_id": new_id(),
                "version": 3,
                "parent_id": v2.record.policy_id,
            }
            payload |= {k: v for k, v in changes.items() if k in payload}
            columns = {k: payload[k] for k in ("family", "version", "kind", "parent_id", "selector", "state_hash")}
            columns |= {k: payload[k] for k in ("feature_spec_hash", "reward_id", "restored_from", "reason")}
            return columns | {
                "id": payload["policy_id"],
                "algorithm": payload["selector"]["algorithm"],
                "payload": payload,
            }

        async def no(match: str, engine: AsyncEngine = w.learner, state: str = "EV002", **changes: Any) -> None:
            await refused(engine, learning_policies, row(**changes), match, state)

        await no("already part of this policy")
        await no("must learn from a verified reward", reward_id="rw-invented")
        await no("must extend the latest", version=4)
        await no("must extend the latest", parent_id=v1.record.policy_id)
        await no("must extend the latest", kind="initial", parent_id=None, reward_id=None)
        # a reward of this experiment cannot train another experiment's policy
        other = PolicyStore(w.learner, w.blobs)
        foreign = await other.initialize("exp-other", LIN_TS, seed=1)
        await no("must learn from a verified reward", family="exp-other", version=2, parent_id=foreign.record.policy_id)
        frozen = LIN_TS.model_copy(update={"prior_variance": 9.0}).model_dump(mode="json")
        await no("frozen", selector=frozen)
        await no("frozen", feature_spec_hash="sha256:" + "0" * 64)

        rollback = {"kind": "rollback", "reward_id": None, "restored_from": v1.record.policy_id, "reason": "why"}
        rollback["state_hash"] = v1.record.state_hash
        await no("the learner cannot roll its own policy back", state="EV001", **rollback)
        for change, match in (
            ({"state_hash": v2.record.state_hash}, "exact state"),
            ({"restored_from": v2.record.policy_id, "state_hash": v2.record.state_hash}, "exact state"),
            ({"restored_from": foreign.record.policy_id, "state_hash": foreign.record.state_hash}, "exact state"),
            ({"reason": "  "}, "needs a reason"),
            ({"reward_id": reward.reward_id}, "only an update applies a reward"),
        ):
            await no(match, engine=w.owner, **(rollback | change))
        fresh = {"family": "exp-new", "version": 1, "kind": "initial", "parent_id": None, "reward_id": None}
        await no("only a rollback restores", **fresh, reason="because")
        await no("only a rollback restores", **fresh, restored_from=v1.record.policy_id)
        await no("only an update applies a reward", **(fresh | {"reward_id": reward.reward_id}))
        mismatched = row(**rollback)
        await refused(w.owner, learning_policies, mismatched | {"id": new_id()}, "payload does not match")
        await refused(w.owner, learning_policies, mismatched | {"algorithm": "uniform"}, "payload does not match")
        await refused(w.owner, learning_policies, mismatched | {"actor": "x"}, "stamped with its own actor")
        await refused(w.eval, learning_policies, mismatched, "", "42501")
        with pytest.raises(PolicyError, match="earlier version"):
            await PolicyStore(w.owner, w.blobs).rollback(EXP, 2, "no-op")

        # choices: made by the current policy, one per generation
        made = v2.select(context(1), 1)
        columns = {
            "id": made.choice_id,
            "learning_policy_id": made.learning_policy_id,
            "experiment_id": EXP,
            "generation": 1,
            "arm": made.arm.value,
            "propensity": made.propensity,
            "rng_seed": made.rng_seed,
            "payload": made.model_dump(mode="json"),
        }
        old = {"learning_policy_id": v1.record.policy_id}
        await refused(
            w.learner,
            strategy_choices,
            columns | old | {"payload": columns["payload"] | old},
            "made by the current policy",
        )
        await refused(w.learner, strategy_choices, columns | {"propensity": 0.5001}, "payload does not match")
        await refused(w.learner, strategy_choices, columns | {"rng_seed": 1}, "payload does not match")
        await refused(w.eval, strategy_choices, columns, "", "42501")
        await w.store.choose(EXP, context(1), 1)
        await refused(w.learner, strategy_choices, columns, "", "23505")
        narrow = SelectorConfig(algorithm=SelectorAlgorithm.UNIFORM, arms=(ARM,))
        await other.initialize("exp-narrow", narrow, seed=1)
        lone = await other.choose("exp-narrow", context(), 0)
        fake = lone.model_dump(mode="json") | {"choice_id": new_id(), "arm": "workflow", "generation": 1}
        await refused(
            w.learner,
            strategy_choices,
            columns
            | {
                k: fake[k]
                for k in ("learning_policy_id", "experiment_id", "generation", "arm", "propensity", "rng_seed")
            }
            | {"id": fake["choice_id"], "payload": fake},
            "has no arm",
        )
        assert await w.store.verify(EXP) == 2

    run(pg_db, body)


def test_a_damaged_or_unfounded_checkpoint_is_detected(pg_db: DbSettings) -> None:
    async def body(w: World) -> None:
        choice = await w.start()
        (bad,) = await archive_for(w.learner, choice, [BAD])
        await w.evaluate(bad.candidate_id)
        reward = await w.issuer.issue(choice.choice_id)
        assert reward is not None
        policy = await w.store.load(EXP)
        # a learner that applies the right reward but stores a state it did not lead to
        policy.update(choice, reward)
        lie = policy.state.model_copy(update={"seed": policy.state.seed + 1})
        policy.record = policy.record.model_copy(update={"state_hash": lie.content_hash()})
        policy.state = lie
        await w.store._save(policy)
        with pytest.raises(PolicyError, match="does not follow from its history"):
            await w.store.verify(EXP)

        class Damaged(InMemoryArtifactStore):
            def get(self, ref: str) -> bytes:
                return w.blobs.get(ref).replace(b'"seed":', b'"seed":1')

        with pytest.raises(PolicyError, match="state does not match"):
            await PolicyStore(w.learner, Damaged()).load(EXP)

    run(pg_db, body)


def test_the_uniform_control_runs_through_the_same_store(pg_db: DbSettings) -> None:
    async def body(w: World) -> None:
        uniform = SelectorConfig(algorithm=SelectorAlgorithm.UNIFORM)
        choice = await w.start(uniform)
        assert choice.propensity == 1 / 7
        (bad,) = await archive_for(w.learner, choice, [BAD])
        await w.evaluate(bad.candidate_id)
        reward = await w.issuer.issue(choice.choice_id)
        assert reward is not None
        policy = await w.store.learn(reward)
        assert policy.select(context(1), 1).propensity == 1 / 7
        assert await w.store.verify(EXP) == 2

    run(pg_db, body)


def test_context_comes_from_the_train_batch(pg_db: DbSettings) -> None:
    async def body(w: World) -> None:
        artifacts = tracking_store()
        batch = [sample_trajectory(artifacts, task_id=f"repo00-t0{i}") for i in range(3)]
        for t in batch:
            await TrajectoryStore(w.learner).save(t, artifacts.records.values())
        ids = [t.trajectory_id for t in batch]
        history = ImprovementHistory(w.learner)
        quiet = await history.cycle(ids, 2)
        assert quiet.dominant_category is None and quiet.recurrence == 0.0 and quiet.knowledge_items == 0
        events = batch[0].events
        assert quiet.median_steps == sum(e.type == "tool_invoked" for e in events) > 0
        assert quiet.median_files == len({e.path for e in events if e.type == "file_modified"}) > 0

        await populate_memory(w.owner, batch)
        async with w.owner.connect() as conn:
            found = (
                await conn.execute(
                    sa.text(
                        "SELECT category, count(DISTINCT trajectory_id) n FROM core.experiences"
                        " WHERE kind = 'failure' AND attribution = 'model' GROUP BY 1 ORDER BY 2 DESC"
                    )
                )
            ).all()
        cycle = await history.cycle(ids, 2)
        top = {r.category for r in found if r.n == found[0].n}
        assert cycle.dominant_category is not None and cycle.dominant_category.value in top
        assert cycle.recurrence == 1.0 and cycle.knowledge_items >= 1
        # environment faults and refuted diagnoses are not failures to learn from: in as many runs, and first in the
        # taxonomy, "planning" would win the tie if either counted
        assert cycle.dominant_category is not FailureCategory.PLANNING
        for attribution, status in (("environment", "hypothesis"), ("model", "refuted")):
            for t in ids:
                values = {"id": new_id(), "a": attribution, "t": t}
                async with w.owner.begin() as conn:
                    await conn.execute(
                        sa.text(
                            "INSERT INTO core.experiences (id, trajectory_id, kind, category, attribution, analyzer,"
                            " confidence, payload) SELECT :id, trajectory_id, 'failure', 'planning', :a, analyzer,"
                            " confidence, payload FROM core.experiences WHERE trajectory_id = :t LIMIT 1"
                        ),
                        values,
                    )
                if status == "refuted":
                    await ExperienceStore(w.eval).set_status(values["id"], HypothesisStatus.REFUTED)
            assert await history.cycle(ids, 2) == cycle
        # another scope shares neither clusters nor knowledge
        elsewhere = await history.cycle(ids, 2, scope="other")
        assert elsewhere.recurrence == 0.0 and elsewhere.knowledge_items == 0
        ctx = await history.context(FeatureSpec(), tuple(StrategyArm), EXP, ids, 2)
        assert len(ctx.values) == 10 + 3 * 7
        with pytest.raises(FeatureError, match="not finalized"):
            await history.cycle([*ids, new_id()], 2)
        with pytest.raises(FeatureError):
            await history.cycle([], 2)

    run(pg_db, body)


def test_policy_cli(
    pg_db: DbSettings, tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_db(monkeypatch, pg_db, tmp_path)
    monkeypatch.setenv("EVOLOOP_ENV_FILE", str(tmp_path / "no.env"))
    from evoloop.cli_db import artifact_root

    async def body(w: World) -> None:
        w.store = PolicyStore(w.learner, LocalArtifactStore(artifact_root()))
        choice = await w.start()
        (bad,) = await archive_for(w.learner, choice, [BAD])
        await w.evaluate(bad.candidate_id)
        reward = await w.issuer.issue(choice.choice_id)
        assert reward is not None
        await w.store.learn(reward)

    run(pg_db, body)

    def cli(*argv: str, code: int = 0) -> Any:
        role = [] if argv[1] == "rollback" else ["--db-role", "owner"]
        assert main([*argv, "--experiment", EXP, *role]) == code
        out = capsys.readouterr()
        return json.loads(out.out) if code == 0 else out.err

    assert cli("policy", "show")["updates"][ARM.value] == 1
    assert cli("policy", "show", "--version", "1")["applied_rewards"] == 0
    assert cli("policy", "episodes")["episodes"][0]["reward"] < 0
    assert cli("policy", "verify")["verified_versions"] == 2
    back = cli("policy", "rollback", "--to-version", "1", "--reason", "start over")
    assert back["policy"]["version"] == 3 and back["applied_rewards"] == 0
    assert [v["kind"] for v in cli("policy", "history")["versions"]] == ["initial", "update", "rollback"]
    assert "no policy version" in cli("policy", "show", "--version", "9", code=2)


def test_m7_tables_are_immutable_by_registration() -> None:
    assert {"core.learning_policies", "core.strategy_choices", "core.verified_rewards"} <= set(IMMUTABLE_TABLES)
