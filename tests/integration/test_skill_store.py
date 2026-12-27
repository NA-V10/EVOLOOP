"""M4 exit criterion (database part): a skill goes proposed -> trial -> validated or rejected with recorded evidence;
the database refuses every shortcut."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.contracts.enums import ProvenanceSource, RunPurpose, SkillValidationStatus
from evoloop.contracts.ids import new_id
from evoloop.contracts.memory import ProceduralMemoryItem
from evoloop.contracts.skill import ProvenanceRef, SkillTrial, TrialPair, TrialRule, decide_trial
from evoloop.db.engine import make_engine
from evoloop.db.settings import LEARNER_ROLE, DbSettings
from evoloop.memory.skills import SkillStore, SkillStoreError
from evoloop.trajectory.store import TrajectoryStore
from tests.db_samples import (
    memory_store,
    proposed_skill,
    register_basics,
    sample_trajectory,
    tracking_store,
    trial_runs,
)
from tests.integration.test_db_integrity import expect_error, sqlstate
from tests.integration.test_memory_store import T0, stored
from tests.pg_support import requires_postgres

pytestmark = requires_postgres


def run(settings: DbSettings, body: Callable[[AsyncEngine], Awaitable[None]], role: str | None = None) -> None:
    async def main() -> None:
        owner = make_engine(settings)
        engine = owner if role is None else make_engine(settings, assume_role=role)
        try:
            await register_basics(owner)
            await body(engine)
        finally:
            await engine.dispose()
            if engine is not owner:
                await owner.dispose()

    asyncio.run(main())


def trial(skill_id: str, version: int, pairs: tuple[TrialPair, ...], rule: TrialRule | None = None) -> SkillTrial:
    rule = rule or TrialRule()
    decision, diff, reason = decide_trial(rule, pairs)
    return SkillTrial(
        trial_id=new_id(),
        skill_id=skill_id,
        skill_version=version,
        rule=rule,
        pairs=pairs,
        paired_diff=diff,
        regressions=sum(p.without_passed and not p.with_passed for p in pairs),
        invocations=sum(p.invoked for p in pairs),
        decision=decision,
        reason=reason,
    )


def pairs_of(runs: list[tuple[str, object, object]], outcomes: list[tuple[bool, bool, bool]]) -> tuple[TrialPair, ...]:
    return tuple(
        TrialPair(
            task_id=task,
            with_trajectory_id=a.trajectory_id,
            without_trajectory_id=b.trajectory_id,  # type: ignore[attr-defined]
            with_passed=w,
            without_passed=o,
            invoked=inv,
        )
        for (task, a, b), (w, o, inv) in zip(runs, outcomes, strict=True)
    )


def test_validated_by_trial_then_in_snapshot_and_procedural_memory(pg_db: DbSettings) -> None:
    async def body(engine: AsyncEngine) -> None:
        (source,) = await stored(engine, ["repo00-t00"])
        store = SkillStore(engine)
        skill = await store.propose(proposed_skill([(ProvenanceSource.TRAJECTORY, source.trajectory_id)]), "test")
        assert (await store.get(skill.skill_id)).validation_status is SkillValidationStatus.PROPOSED
        assert (await store.snapshot()).skills == ()  # proposed skills are never offered to the agent
        await store.start_trial(skill.skill_id)
        runs = await trial_runs(engine, ["repo00-t01", "repo00-t02"])
        decided = await store.record_trial(
            trial(skill.skill_id, 1, pairs_of(runs, [(True, False, True), (True, True, True)]))
        )
        assert decided.validation_status is SkillValidationStatus.VALIDATED
        (recorded,) = await store.trials(skill.skill_id)
        assert recorded.decision is SkillValidationStatus.VALIDATED and recorded.paired_diff == 0.5

        library = await store.snapshot()
        assert [s.skill_id for s in library.skills] == [skill.skill_id]
        assert (await store.library(library.snapshot_id)) == library
        memory = memory_store(engine)
        added = await memory.add(
            ProceduralMemoryItem(
                item_id=new_id(),
                lineage_id=new_id(),
                version=1,
                confidence=0.6,
                created_by="test",
                valid_from=T0,
                skill=library.skills[0],
                provenance=(ProvenanceRef(source_type=ProvenanceSource.SKILL, source_id=skill.skill_id),),
            )
        )
        assert added.created

        await store.retire(skill.skill_id, SkillValidationStatus.DEPRECATED)
        assert (await store.snapshot()).skills == ()
        assert (await store.library(library.snapshot_id)).skills == library.skills  # old snapshots stay frozen
        async with engine.connect() as conn:
            audit = (
                (await conn.execute(text("SELECT action FROM audit.audit_log WHERE entity_type = 'skill' ORDER BY id")))
                .scalars()
                .all()
            )
            runs_stored = (await conn.execute(text("SELECT count(*) FROM core.skill_trial_runs"))).scalar_one()
        assert audit == ["skill.in_trial", "skill.validated", "skill.deprecated"]
        assert runs_stored == 4

    run(pg_db, body)


def test_rejected_by_trial(pg_db: DbSettings) -> None:
    async def body(engine: AsyncEngine) -> None:
        (source,) = await stored(engine, ["repo00-t00"])
        store = SkillStore(engine)
        skill = await store.propose(proposed_skill([(ProvenanceSource.TRAJECTORY, source.trajectory_id)]), "test")
        await store.start_trial(skill.skill_id)
        runs = await trial_runs(engine, ["repo00-t01", "repo00-t02"])
        rejected = await store.record_trial(
            trial(skill.skill_id, 1, pairs_of(runs, [(True, True, True), (False, True, True)]))
        )
        assert rejected.validation_status is SkillValidationStatus.REJECTED
        assert "regression" in (await store.trials(skill.skill_id))[0].reason
        with pytest.raises(SkillStoreError):
            await store.retire(skill.skill_id, SkillValidationStatus.DEPRECATED)

    run(pg_db, body, role=LEARNER_ROLE)  # the learning plane can do all of this with its own role


def test_the_database_refuses_shortcuts(pg_db: DbSettings) -> None:
    async def body(engine: AsyncEngine) -> None:
        (source,) = await stored(engine, ["repo00-t00"])
        (pilot,) = await stored(engine, ["repo00-t00"], RunPurpose.PILOT)
        store = SkillStore(engine)
        skill = await store.propose(proposed_skill([(ProvenanceSource.TRAJECTORY, source.trajectory_id)]), "test")
        sid = skill.skill_id
        # no evidence, or evidence from a pilot run
        with pytest.raises(DBAPIError) as info:
            await store.propose(
                proposed_skill([(ProvenanceSource.TRAJECTORY, pilot.trajectory_id)], "other_skill"), "t"
            )
        assert sqlstate(info.value) == "EV002"
        orphan = new_id()
        await expect_error(
            engine,
            f"INSERT INTO core.skills (id, lineage_id, version, name, created_by, payload)"
            f" VALUES ('{orphan}', '{orphan}', 1, 'x', 't', '{{}}')",
            "EV002",
            "no evidence",
        )
        # born past proposed, or a version without its predecessor
        born = new_id()
        await expect_error(
            engine,
            f"INSERT INTO core.skills (id, lineage_id, version, name, status, created_by, payload)"
            f" VALUES ('{born}', '{born}', 1, 'x', 'validated', 't', '{{}}')",
            "EV002",
            "a new skill is proposed",
        )
        await expect_error(
            engine,
            f"INSERT INTO core.skills (id, lineage_id, version, name, created_by, payload)"
            f" VALUES ('{born}', '{born}', 2, 'x', 't', '{{}}')",
            "EV002",
            "no previous version",
        )
        # a trial for a skill that is not in trial
        await expect_error(
            engine,
            f"INSERT INTO core.skill_trials (id, skill_id, decision, paired_diff, rule_hash, payload) VALUES"
            f" ('{new_id()}', '{sid}', 'rejected', 0, 'h', '{{\"skill_version\": 1, \"decision\": \"rejected\"}}')",
            "EV002",
            "not in trial",
        )
        # validated without a trial, skipping the trial, editing content, deleting
        await expect_error(
            engine, f"UPDATE core.skills SET status = 'validated' WHERE id = '{sid}'", "EV001", "cannot move"
        )
        await expect_error(
            engine, f"UPDATE core.skills SET name = 'renamed' WHERE id = '{sid}'", "EV001", "only the status"
        )
        await expect_error(engine, f"DELETE FROM core.skills WHERE id = '{sid}'", "EV001", "cannot be deleted")
        await store.start_trial(sid)
        await expect_error(
            engine, f"UPDATE core.skills SET status = 'validated' WHERE id = '{sid}'", "EV002", "recorded trial"
        )
        # a trial whose runs are not skill_trial runs of the paired task
        artifacts = tracking_store()
        train_run = sample_trajectory(artifacts, task_id="repo00-t05")
        await TrajectoryStore(engine).save(train_run, artifacts.records.values())
        ((task, a, _),) = await trial_runs(engine, ["repo00-t05"])
        bad = (
            TrialPair(
                task_id=task,
                with_trajectory_id=a.trajectory_id,
                without_trajectory_id=train_run.trajectory_id,
                with_passed=True,
                without_passed=False,
                invoked=True,
            ),
        )
        with pytest.raises(DBAPIError) as info:
            await store.record_trial(trial(sid, 1, bad, TrialRule(min_pairs=1)))
        assert sqlstate(info.value) == "EV002" and "skill_trial run" in str(info.value)
        assert (await store.get(sid)).validation_status is SkillValidationStatus.IN_TRIAL  # rolled back as a whole
        # a trial for a different version than the skill's
        with pytest.raises(DBAPIError) as info:
            await store.record_trial(trial(sid, 2, (), TrialRule(min_pairs=1)))
        assert sqlstate(info.value) == "EV002"
        # snapshots and procedural memory take validated skills only
        snap = new_id()
        async with engine.begin() as conn:
            await conn.execute(
                text(f"INSERT INTO core.skill_snapshots (id, items_hash, item_count) VALUES ('{snap}', 'h', 1)")
            )
        await expect_error(
            engine,
            f"INSERT INTO core.skill_snapshot_items (snapshot_id, skill_id) VALUES ('{snap}', '{sid}')",
            "EV002",
            "validated skills only",
        )
        with pytest.raises(DBAPIError) as info:
            await memory_store(engine).add(
                ProceduralMemoryItem(
                    item_id=new_id(),
                    lineage_id=new_id(),
                    version=1,
                    confidence=0.5,
                    created_by="t",
                    valid_from=T0,
                    skill=skill,
                    provenance=(ProvenanceRef(source_type=ProvenanceSource.SKILL, source_id=sid),),
                )
            )
        assert sqlstate(info.value) == "EV002" and "validated skill" in str(info.value)

    run(pg_db, body)
