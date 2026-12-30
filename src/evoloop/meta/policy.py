"""The REPO meta-policy and its versioned store (methodology section 6.3, ADR-026).

:class:`RepoPolicy` is the selector itself: one policy version in memory. :class:`PolicyStore` persists its versions.
A version's state is an artifact whose hash is its content hash, so a stored checkpoint is exact or it is refused.
The versions of a family (an experiment) form an append-only chain and the latest one is the current policy:
an update applies one verified reward; a rollback appends a version that restores an earlier state.

The uniform control (B3), the bandit (B4) and the ablations differ only in their ``SelectorConfig``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from evoloop.contracts.enums import PolicyChangeKind
from evoloop.contracts.evaluation import VerifiedReward
from evoloop.contracts.experiment import SelectorConfig
from evoloop.contracts.ids import new_id
from evoloop.contracts.meta import FeatureSpec, LearningContext, LearningPolicyRecord, PolicyState, StrategyChoice
from evoloop.contracts.protocols import ArtifactStore, StrategySelector
from evoloop.db.tables import learning_policies, strategy_choices, verified_rewards
from evoloop.meta.bandit import PolicyError, initial_state, select, selection_seed, update
from evoloop.trajectory.store import TrackingArtifactStore, TrajectoryStore


def next_state(
    record: LearningPolicyRecord,
    states: Mapping[str, PolicyState],
    stored: PolicyState,
    applied: tuple[StrategyChoice, float] | None,
) -> PolicyState:
    """The state ``record`` must have, given the states of earlier versions (by policy id) and, for an update, the
    choice and reward it applied. An initial state takes only its seed and feature list from ``stored``."""
    if record.kind is PolicyChangeKind.INITIAL:
        return initial_state(record.selector, seed=stored.seed, features=stored.features)
    if record.kind is PolicyChangeKind.ROLLBACK:
        return states[str(record.restored_from)]
    if applied is None:
        raise PolicyError(f"version {record.version} of {record.family} applies a reward that is not known")
    choice, value = applied
    return update(states[str(record.parent_id)], choice.context, choice.arm, value, str(record.reward_id))


class RepoPolicy:
    """One policy version. ``update`` returns the record of the next version and moves this object to it."""

    def __init__(
        self, record: LearningPolicyRecord, state: PolicyState, *, id_factory: Callable[[], str] = new_id
    ) -> None:
        if state.content_hash() != record.state_hash:
            raise PolicyError(f"state does not match policy {record.policy_id}")
        self.record = record
        self.state = state
        self._new_id = id_factory

    @classmethod
    def initial(
        cls,
        family: str,
        selector: SelectorConfig,
        *,
        seed: int,
        features: FeatureSpec | None = None,
        id_factory: Callable[[], str] = new_id,
    ) -> RepoPolicy:
        state = initial_state(selector, seed=seed, features=features)
        record = LearningPolicyRecord(
            policy_id=id_factory(),
            family=family,
            version=1,
            selector=selector,
            feature_spec_hash=state.features.content_hash(),
            state_hash=state.content_hash(),
        )
        return cls(record, state, id_factory=id_factory)

    def select(self, context: LearningContext, generation: int) -> StrategyChoice:
        """Deterministic: the same policy version, context and generation always give the same arm."""
        chosen = select(self.state, context, selection_seed(self.state, self.record.family, generation))
        return StrategyChoice(
            choice_id=self._new_id(),
            learning_policy_id=self.record.policy_id,
            experiment_id=self.record.family,
            generation=generation,
            context=context,
            arm=chosen.arm,
            arm_scores=chosen.scores,
            arm_propensities=chosen.propensities,
            propensity=chosen.propensities[chosen.arm],
            rng_seed=chosen.rng_seed,
        )

    def update(self, choice: StrategyChoice, reward: VerifiedReward) -> LearningPolicyRecord:
        if not isinstance(reward, VerifiedReward):
            raise PolicyError("the policy learns only from a VerifiedReward")
        if reward.choice_id != choice.choice_id or choice.experiment_id != self.record.family:
            raise PolicyError("the reward, the choice and the policy do not belong together")
        state = update(self.state, choice.context, choice.arm, reward.reward, reward.reward_id)
        return self._advance(state, PolicyChangeKind.UPDATE, reward_id=reward.reward_id)

    def rollback(self, target: RepoPolicy, reason: str) -> LearningPolicyRecord:
        """Restore ``target``'s exact state as the next version."""
        old = target.record
        if old.family != self.record.family or old.version >= self.record.version:
            raise PolicyError("a rollback goes to an earlier version of the same family")
        return self._advance(target.state, PolicyChangeKind.ROLLBACK, restored_from=old.policy_id, reason=reason)

    def _advance(self, state: PolicyState, kind: PolicyChangeKind, **extra: str) -> LearningPolicyRecord:
        self.record = LearningPolicyRecord(
            policy_id=self._new_id(),
            family=self.record.family,
            version=self.record.version + 1,
            kind=kind,
            parent_id=self.record.policy_id,
            selector=self.record.selector,
            feature_spec_hash=self.record.feature_spec_hash,
            state_hash=state.content_hash(),
            **extra,
        )
        self.state = state
        return self.record


class PolicyStore:
    """Policy versions and strategy choices. The learner role may append updates; a rollback needs the operator."""

    def __init__(self, engine: AsyncEngine, blobs: ArtifactStore, *, id_factory: Callable[[], str] = new_id) -> None:
        self.engine = engine
        self.blobs = blobs
        self._new_id = id_factory

    async def initialize(
        self, family: str, selector: SelectorConfig, *, seed: int, features: FeatureSpec | None = None
    ) -> RepoPolicy:
        policy = RepoPolicy.initial(family, selector, seed=seed, features=features, id_factory=self._new_id)
        await self._save(policy)
        return policy

    async def history(self, family: str) -> list[LearningPolicyRecord]:
        stmt = sa.select(learning_policies.c.payload).where(learning_policies.c.family == family)
        async with self.engine.connect() as conn:
            rows = (await conn.execute(stmt.order_by(learning_policies.c.version))).scalars().all()
        return [LearningPolicyRecord.model_validate(r) for r in rows]

    async def load(self, family: str, version: int | None = None) -> RepoPolicy:
        """A stored version (default: the latest), verified against its hash."""
        stmt = sa.select(learning_policies.c.payload).where(learning_policies.c.family == family)
        if version is not None:
            stmt = stmt.where(learning_policies.c.version == version)
        async with self.engine.connect() as conn:
            row = (await conn.execute(stmt.order_by(learning_policies.c.version.desc()).limit(1))).scalar_one_or_none()
        if row is None:
            raise PolicyError(f"no policy version {version or ''} for {family}".replace("  ", " "))
        record = LearningPolicyRecord.model_validate(row)
        state = PolicyState.model_validate_json(self.blobs.get(record.state_hash))
        return RepoPolicy(record, state, id_factory=self._new_id)

    async def choose(self, family: str, context: LearningContext, generation: int) -> StrategyChoice:
        """The current policy's choice for ``generation``; if one was already made, that one."""
        made = await self._choice(
            strategy_choices.c.experiment_id == family, strategy_choices.c.generation == generation
        )
        if made is not None:
            return made
        choice = (await self.load(family)).select(context, generation)
        async with self.engine.begin() as conn:
            await conn.execute(
                sa.insert(strategy_choices).values(
                    id=choice.choice_id,
                    learning_policy_id=choice.learning_policy_id,
                    experiment_id=family,
                    generation=generation,
                    arm=choice.arm.value,
                    propensity=choice.propensity,
                    rng_seed=choice.rng_seed,
                    payload=choice.model_dump(mode="json"),
                )
            )
        return choice

    async def choice(self, choice_id: str) -> StrategyChoice:
        found = await self._choice(strategy_choices.c.id == choice_id)
        if found is None:
            raise PolicyError(f"no strategy choice {choice_id}")
        return found

    async def learn(self, reward: VerifiedReward) -> RepoPolicy:
        """Apply one verified reward and checkpoint the new version."""
        choice = await self.choice(reward.choice_id)
        policy = await self.load(choice.experiment_id)
        policy.update(choice, reward)
        await self._save(policy)
        return policy

    async def rollback(self, family: str, version: int, reason: str) -> RepoPolicy:
        if not reason.strip():
            raise PolicyError("a rollback needs a reason")
        policy = await self.load(family)
        policy.rollback(await self.load(family, version), reason.strip())
        await self._save(policy)
        return policy

    async def verify(self, family: str) -> int:
        """Replay the whole chain from version 1 and compare every state hash; returns the number of versions."""
        records = await self.history(family)
        if not records:
            raise PolicyError(f"no policy for {family}")
        states: dict[str, PolicyState] = {}
        for r in records:
            stored = (await self.load(family, r.version)).state
            applied = await self._applied(r.reward_id) if r.reward_id else None
            expected = next_state(r, states, stored, applied)
            if expected.content_hash() != r.state_hash:
                raise PolicyError(f"version {r.version} of {family} does not follow from its history")
            states[r.policy_id] = stored
        return len(records)

    # ------------------------------------------------------------ helpers

    async def _applied(self, reward_id: str) -> tuple[StrategyChoice, float]:
        stmt = (
            sa.select(strategy_choices.c.payload, verified_rewards.c.reward)
            .join(verified_rewards, verified_rewards.c.choice_id == strategy_choices.c.id)
            .where(verified_rewards.c.id == reward_id)
        )
        async with self.engine.connect() as conn:
            row = (await conn.execute(stmt)).one()
        return StrategyChoice.model_validate(row.payload), float(row.reward)

    async def _choice(self, *where: Any) -> StrategyChoice | None:
        async with self.engine.connect() as conn:
            row = (await conn.execute(sa.select(strategy_choices.c.payload).where(*where))).scalar_one_or_none()
        return None if row is None else StrategyChoice.model_validate(row)

    async def _save(self, policy: RepoPolicy) -> None:
        artifacts = TrackingArtifactStore(self.blobs)
        ref = artifacts.put(policy.state.canonical_json().encode("utf-8"), "application/json")
        if ref != policy.record.state_hash:
            raise PolicyError("the stored state does not hash to the policy's state hash")
        async with self.engine.begin() as conn:
            await TrajectoryStore(self.engine).register_artifacts(artifacts.records.values(), conn)
            await self._insert(conn, policy.record)

    @staticmethod
    async def _insert(conn: AsyncConnection, r: LearningPolicyRecord) -> None:
        await conn.execute(
            sa.insert(learning_policies).values(
                id=r.policy_id,
                family=r.family,
                version=r.version,
                kind=r.kind.value,
                parent_id=r.parent_id,
                algorithm=r.selector.algorithm.value,
                selector=r.selector.model_dump(mode="json"),
                feature_spec_hash=r.feature_spec_hash,
                state_hash=r.state_hash,
                reward_id=r.reward_id,
                restored_from=r.restored_from,
                reason=r.reason,
                payload=r.model_dump(mode="json"),
            )
        )


def _conforms(policy: RepoPolicy) -> StrategySelector:
    """Static check (mypy): RepoPolicy implements the StrategySelector protocol."""
    return policy
