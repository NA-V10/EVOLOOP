"""Skill store: the skill lifecycle with its evidence, paired trials and snapshots (architecture.md section 4.5).

``proposed → in_trial → validated | rejected``, then ``validated → deprecated | rolled_back``. The database enforces
the transitions, requires evidence for every skill, and lets a skill become validated or rejected only through a
recorded trial with that decision, whose runs are finalized ``skill_trial`` trajectories of the paired tasks
(ADR-023). Snapshots hold validated skills only; an agent run sees exactly one snapshot (:class:`SkillLibrary`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from evoloop.contracts.base import canonical_json, sha256_hex
from evoloop.contracts.enums import SkillValidationStatus
from evoloop.contracts.ids import new_id
from evoloop.contracts.skill import Skill, SkillLibrary, SkillTrial
from evoloop.db.tables import (
    skill_evidence,
    skill_snapshot_items,
    skill_snapshots,
    skill_trial_runs,
    skill_trials,
    skills,
)

RETIRED = (SkillValidationStatus.DEPRECATED, SkillValidationStatus.ROLLED_BACK)


class SkillStoreError(ValueError):
    pass


class SkillStore:
    def __init__(self, engine: AsyncEngine, *, id_factory: Callable[[], str] = new_id) -> None:
        self.engine = engine
        self._new_id = id_factory

    async def propose(self, skill: Skill, created_by: str, scope: str | None = None) -> Skill:
        if skill.validation_status is not SkillValidationStatus.PROPOSED:
            raise SkillStoreError("a new skill is proposed")
        async with self.engine.begin() as conn:
            await conn.execute(
                insert(skills).values(
                    id=skill.skill_id,
                    lineage_id=skill.lineage_id,
                    version=skill.version,
                    name=skill.name,
                    status=skill.validation_status.value,
                    created_by=created_by,
                    scope=scope,
                    payload=skill.model_dump(mode="json"),
                )
            )
            await conn.execute(
                insert(skill_evidence).values(
                    [
                        {
                            "skill_id": skill.skill_id,
                            "source_type": r.source_type.value,
                            "source_id": r.source_id,
                            "relation": r.relation.value,
                        }
                        for r in skill.evidence
                    ]
                )
            )
        return skill

    async def get(self, skill_id: str) -> Skill:
        async with self.engine.connect() as conn:
            row = (
                await conn.execute(sa.select(skills.c.payload, skills.c.status).where(skills.c.id == skill_id))
            ).first()
        if row is None:
            raise SkillStoreError(f"skill {skill_id} does not exist")
        return self._skill(row)

    async def find(self, status: SkillValidationStatus | None = None) -> list[Skill]:
        stmt = sa.select(skills.c.payload, skills.c.status).order_by(skills.c.created_at, skills.c.id)
        if status is not None:
            stmt = stmt.where(skills.c.status == status.value)
        async with self.engine.connect() as conn:
            return [self._skill(r) for r in await conn.execute(stmt)]

    async def start_trial(self, skill_id: str) -> None:
        await self._move(skill_id, SkillValidationStatus.PROPOSED, SkillValidationStatus.IN_TRIAL)

    async def record_trial(self, trial: SkillTrial) -> Skill:
        """Store the trial and its paired runs, and move the skill to the trial's decision, in one transaction."""
        async with self.engine.begin() as conn:
            await conn.execute(
                insert(skill_trials).values(
                    id=trial.trial_id,
                    skill_id=trial.skill_id,
                    decision=trial.decision.value,
                    paired_diff=trial.paired_diff,
                    rule_hash=trial.rule.content_hash(),
                    payload=trial.model_dump(mode="json"),
                )
            )
            runs = []
            for p in trial.pairs:
                for arm, trajectory_id in (("with", p.with_trajectory_id), ("without", p.without_trajectory_id)):
                    runs.append(
                        {"trial_id": trial.trial_id, "trajectory_id": trajectory_id, "arm": arm, "task_id": p.task_id}
                    )
            if runs:
                await conn.execute(insert(skill_trial_runs).values(runs))
            await self._move(trial.skill_id, SkillValidationStatus.IN_TRIAL, trial.decision, conn)
        return await self.get(trial.skill_id)

    async def trials(self, skill_id: str) -> list[SkillTrial]:
        async with self.engine.connect() as conn:
            rows = await conn.execute(
                sa.select(skill_trials.c.payload)
                .where(skill_trials.c.skill_id == skill_id)
                .order_by(skill_trials.c.created_at, skill_trials.c.id)
            )
            return [SkillTrial.model_validate(p) for (p,) in rows]

    async def retire(self, skill_id: str, status: SkillValidationStatus) -> None:
        if status not in RETIRED:
            raise SkillStoreError(f"retire() sets one of {[s.value for s in RETIRED]}")
        await self._move(skill_id, SkillValidationStatus.VALIDATED, status)

    async def snapshot(self, scope: str | None = None) -> SkillLibrary:
        """Freeze the currently validated skills of ``scope`` into a library."""
        async with self.engine.begin() as conn:
            rows = (
                await conn.execute(
                    sa.select(skills.c.payload, skills.c.status)
                    .where(
                        skills.c.status == SkillValidationStatus.VALIDATED.value,
                        skills.c.scope.is_not_distinct_from(scope),
                    )
                    .order_by(skills.c.id)
                )
            ).all()
            found = [self._skill(r) for r in rows]
            library = SkillLibrary(snapshot_id=self._new_id(), skills=tuple(found))
            await conn.execute(
                insert(skill_snapshots).values(
                    id=library.snapshot_id,
                    items_hash="sha256:" + sha256_hex(canonical_json([[s.skill_id, s.version] for s in found])),
                    item_count=len(found),
                )
            )
            if found:
                await conn.execute(
                    insert(skill_snapshot_items).values(
                        [{"snapshot_id": library.snapshot_id, "skill_id": s.skill_id} for s in found]
                    )
                )
        return library

    async def library(self, snapshot_id: str) -> SkillLibrary:
        """The snapshot's skills as validated at snapshot time (a later deprecation does not change a snapshot)."""
        async with self.engine.connect() as conn:
            exists = (
                await conn.execute(sa.select(skill_snapshots.c.id).where(skill_snapshots.c.id == snapshot_id))
            ).first()
            if exists is None:
                raise SkillStoreError(f"skill snapshot {snapshot_id} does not exist")
            rows = await conn.execute(
                sa.select(skills.c.payload)
                .join(skill_snapshot_items, skill_snapshot_items.c.skill_id == skills.c.id)
                .where(skill_snapshot_items.c.snapshot_id == snapshot_id)
                .order_by(skills.c.id)
            )
            found = [
                Skill.model_validate(dict(p) | {"validation_status": SkillValidationStatus.VALIDATED.value})
                for (p,) in rows
            ]
        return SkillLibrary(snapshot_id=snapshot_id, skills=tuple(found))

    # ------------------------------------------------------------ internals

    def _skill(self, row: Any) -> Skill:
        return Skill.model_validate(dict(row.payload) | {"validation_status": row.status})

    async def _move(
        self,
        skill_id: str,
        old: SkillValidationStatus,
        new: SkillValidationStatus,
        conn: AsyncConnection | None = None,
    ) -> None:
        stmt = sa.update(skills).where(skills.c.id == skill_id, skills.c.status == old.value).values(status=new.value)
        if conn is None:
            async with self.engine.begin() as fresh:
                done = await fresh.execute(stmt)
        else:
            done = await conn.execute(stmt)
        if done.rowcount != 1:
            raise SkillStoreError(f"skill {skill_id} is not {old.value}")
