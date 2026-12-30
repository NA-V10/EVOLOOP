"""M8, offline: what interrupts an experiment (a crash at any step, a human decision, an outage, a spent budget, a
changed environment), and that running it again finishes it without repeating or losing anything."""

from __future__ import annotations

import asyncio
import dataclasses
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa

from evoloop.contracts.enums import CandidateStatus
from evoloop.contracts.experiment import ExperimentConfig
from evoloop.contracts.model import ChatRequest, ChatResponse
from evoloop.contracts.study import CheckpointResult, StudyPlan
from evoloop.db.settings import DbSettings
from evoloop.evolution.archive import ApprovalQueue
from evoloop.evolution.harness_store import HarnessStore
from evoloop.experiments.audit import audit
from evoloop.experiments.export import Bundle, export_experiment
from evoloop.experiments.fairness import FairnessViolationError
from evoloop.experiments.journal import ExperimentLog, Step
from evoloop.experiments.manager import ApprovalRequiredError, ExperimentManager
from evoloop.experiments.setup import RUN_OVERSHOOT_USD, ExperimentError
from evoloop.memory.skills import SkillStore
from evoloop.runtime.outage import OutageError
from evoloop.runtime.providers.errors import ProviderError
from evoloop.runtime.redaction import Redactor
from evoloop.runtime.spend import BudgetExhaustedError, SpendLedger
from tests import factories
from tests.pg_support import requires_postgres
from tests.study_support import (
    ScriptedImprover,
    Study,
    environment,
    run_fixed_arm,
    study_config,
    study_plan,
    study_tasks,
    with_study,
)

pytestmark = requires_postgres
ONE: dict[str, Any] = {"schedule": {"generations": 1, "test_checkpoints": [0, 1]}}
B4 = "scripted.b4-s3"


class Crash(BaseException):
    """The process dies: nothing in the code under test may catch this."""


async def rows(s: Study, sql: str) -> list[Any]:
    async with s.owner.connect() as conn:
        return list((await conn.execute(sa.text(sql))).all())


async def value(s: Study, sql: str) -> Any:
    ((v,),) = await rows(s, sql)
    return v


async def rates(s: Study, experiment_id: str) -> list[float | None]:
    out: list[float | None] = []
    for r in await ExperimentLog(s.evaluator, experiment_id).results():
        graded = [e for e in r.evaluations if e.attribution.value != "environment"]
        out.append(sum(e.passed for e in graded) / len(graded) if graded else None)
    return out


async def assert_audited(s: Study, experiment_id: str) -> dict[str, Any]:
    """The export of an experiment that was interrupted or went wrong still adds up, record by record."""
    repositories = {t: "test-repo" for t in study_tasks() if t.startswith("test-")}
    root = await export_experiment(
        s.evaluator, s.services().blobs, experiment_id, s.tmp / "audited", Redactor(()), repositories
    )
    found = audit(Bundle(root))
    assert found["problems"] == []
    return found


async def finish(s: Study, config: ExperimentConfig, limit: int) -> tuple[dict[str, Any], int]:
    """Start again after every crash, each time as a new process would."""
    for crashes in range(limit):
        try:
            return await s.run(config), crashes
        except Crash:
            continue
    raise AssertionError(f"not finished after {limit} crashes")


async def assert_the_uninterrupted_outcome(s: Study) -> None:
    """What a B4 run without any interruption leaves behind (see test_experiment_manager.py), nothing twice."""
    assert await rates(s, B4) == [0.5, 0.75, 1.0]
    arms = await rows(s, "SELECT arm FROM core.strategy_choices ORDER BY generation")
    assert [a.arm for a in arms] == ["semantic_consolidation", "planning_policy"]
    kinds = Counter(r.kind for r in await rows(s, "SELECT kind FROM core.promotions"))
    assert kinds == {"initialize": 1, "skills": 1, "reject": 1, "promote": 1}
    counts = {
        "core.candidates": 2,
        "core.verified_rewards": 2,
        "core.learning_policies": 3,
        "core.skill_trials": 1,
        "sealed.experiment_results": 3,
    }
    for table, n in counts.items():
        assert await value(s, f"SELECT count(*) FROM {table}") == n, table
    assert await value(s, "SELECT count(*) FROM core.memory_items WHERE memory_type = 'episodic'") == 8
    assert await value(s, "SELECT count(*) - count(DISTINCT trajectory_id) FROM core.experiences") == 0
    keys = [r.key for r in await rows(s, "SELECT key FROM sealed.experiment_steps ORDER BY seq")]
    assert len(set(keys)) == len(keys) and keys[-1] == "completed"


def test_a_crash_after_any_step_but_before_its_record_repeats_only_that_step(
    pg_db: DbSettings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worst moment: the step's work is stored, the journal does not know. Crashes there once for every step."""
    crashed: set[str] = set()
    write, record = ExperimentLog._write, ExperimentLog.record

    async def dying_write(self: ExperimentLog, key: str, payload: Step) -> None:
        if key not in crashed:
            crashed.add(key)
            raise Crash(key)
        await write(self, key, payload)

    async def dying_record(self: ExperimentLog, result: CheckpointResult) -> None:
        if result.result_id not in crashed:
            crashed.add(result.result_id)
            raise Crash(result.result_id)
        await record(self, result)

    monkeypatch.setattr(ExperimentLog, "_write", dying_write)
    monkeypatch.setattr(ExperimentLog, "record", dying_record)

    async def body(s: Study) -> None:
        done, crashes = await finish(s, study_config("B4"), 200)
        steps = await value(s, "SELECT count(*) FROM sealed.experiment_steps")
        assert crashes == len(crashed) == steps + 3  # every step and every checkpoint result, once each
        await assert_the_uninterrupted_outcome(s)
        # Repeated runs were paid for twice and the books say so.
        assert done[B4]["learning_usd"] > 0 and s.ledger.spent() == pytest.approx(
            sum(done[B4]["usd_by_phase"].values())
        )
        found = await assert_audited(s, B4)
        assert found["uncited_test_runs"] == 12  # each test run was made twice; the first ones count nowhere

    asyncio.run(with_study(pg_db, tmp_path, body))


def test_a_crash_in_the_middle_of_runs_and_evaluations_keeps_what_was_finished(
    pg_db: DbSettings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dies in every 29th model call, and once between a candidate's commit and its database row."""
    commit = HarnessStore.commit_version
    orphaned: list[str] = []

    def dying_commit(self: HarnessStore, *args: Any, **kwargs: Any) -> str:
        out = commit(self, *args, **kwargs)
        if kwargs.get("candidate_id") and not orphaned:
            orphaned.append(kwargs["candidate_id"])
            raise Crash("after the commit")
        return out

    monkeypatch.setattr(HarnessStore, "commit_version", dying_commit)

    async def body(s: Study) -> None:
        inner = s.coder

        class Dying:
            calls = 0

            async def complete(self, request: ChatRequest) -> ChatResponse:
                Dying.calls += 1
                if Dying.calls % 29 == 0:
                    raise Crash("in a model call")
                return await inner.complete(request)

        s.coder = Dying()
        done, crashes = await finish(s, study_config("B4"), 60)
        assert crashes > 5 and orphaned
        await assert_the_uninterrupted_outcome(s)
        assert done[B4]["interrupted_runs_usd"] > 0  # half-finished runs cost money but produced nothing
        ids = {str(r.id) for r in await rows(s, "SELECT id FROM core.candidates")}
        assert orphaned[0] not in ids  # its branch stays as a leftover; the candidate got a new id
        # Evaluations continued instead of starting over: one parent and one child run per candidate and stage.
        runs = await rows(
            s, "SELECT candidate_id, stage, role, count(*) AS n FROM sealed.benchmark_runs GROUP BY 1,2,3"
        )
        assert runs and all(r.n == 1 for r in runs)
        await assert_audited(s, B4)

    asyncio.run(with_study(pg_db, tmp_path, body))


@pytest.mark.parametrize("approve", [False, True])
def test_a_high_risk_candidate_pauses_the_experiment_until_a_human_decides(
    pg_db: DbSettings, tmp_path: Path, approve: bool
) -> None:
    async def body(s: Study) -> None:
        s.improver = ScriptedImprover(ask=True)
        for _ in range(2):  # asking again changes nothing and proposes nothing new
            with pytest.raises(ApprovalRequiredError) as info:
                await run_fixed_arm(s, "tool_policy")
        (candidate_id,) = info.value.candidate_ids
        assert s.improver.calls == 1 and await rates(s, B4) == [0.5]
        evaluated = "SELECT count(*) FROM sealed.trajectories WHERE purpose = 'selection_eval'"
        assert await value(s, evaluated) == 0
        with pytest.raises(ExperimentError, match="not completed"):
            await export_experiment(s.evaluator, s.services().blobs, B4, tmp_path / "out", Redactor(()), {})
        decided = await ApprovalQueue(s.owner).decide(candidate_id, approve=approve, note="reviewed")
        assert decided.status is (CandidateStatus.PROPOSED if approve else CandidateStatus.REJECTED)
        await run_fixed_arm(s, "tool_policy")
        assert await rates(s, B4) == [0.5, 0.75] and s.improver.calls == 1
        # Approval allows an evaluation, it does not replace one. A denial is not evidence, so it earns no reward.
        assert (await value(s, evaluated) > 0) is approve
        assert await value(s, "SELECT count(*) FROM core.verified_rewards") == int(approve)
        assert await value(s, f"SELECT status FROM core.candidates WHERE id = '{candidate_id}'") == "rejected"
        await assert_audited(s, B4)

    asyncio.run(with_study(pg_db, tmp_path, body))


def test_siblings_of_a_promoted_candidate_are_superseded(pg_db: DbSettings, tmp_path: Path) -> None:
    async def body(s: Study) -> None:
        await run_fixed_arm(s, "planning_policy", candidates=2)
        steps = await rows(s, "SELECT payload FROM sealed.experiment_steps WHERE key LIKE 'g1/evaluate/%' ORDER BY key")
        assert [r.payload["decision"] for r in steps] == ["promote", "superseded"]
        assert await rates(s, B4) == [0.5, 1.0]
        assert await value(s, "SELECT count(*) FROM core.verified_rewards") == 1
        await assert_audited(s, B4)

    asyncio.run(with_study(pg_db, tmp_path, body))


def test_an_outage_stops_the_experiment_instead_of_filling_it_with_faults(pg_db: DbSettings, tmp_path: Path) -> None:
    async def body(s: Study) -> None:
        inner = s.coder

        class Flaky:
            calls = 0
            down = True

            async def complete(self, request: ChatRequest) -> ChatResponse:
                Flaky.calls += 1
                if Flaky.down and Flaky.calls > 30:
                    raise ProviderError("503 service unavailable")
                return await inner.complete(request)

        s.coder = Flaky()
        config = study_config("B1", **ONE)
        with pytest.raises(OutageError, match=r"model provider unavailable.*503"):
            await s.run(config)
        faults = "SELECT count(*) FROM {} WHERE outcome = 'env_error'"
        n = await value(s, faults.format("core.trajectories")) + await value(s, faults.format("sealed.trajectories"))
        assert n <= 3
        before = Flaky.calls
        with pytest.raises(OutageError):  # still down: a few calls, then it stops again
            await s.run(config)
        assert Flaky.calls - before <= 4
        Flaky.down = False
        await s.run(config)
        assert await rates(s, "scripted.b1-s3") == [0.5, 0.5]
        results = await ExperimentLog(s.evaluator, "scripted.b1-s3").results()
        assert all(e.attribution.value == "model" for r in results for e in r.evaluations)
        await assert_audited(s, "scripted.b1-s3")

    asyncio.run(with_study(pg_db, tmp_path, body))


def test_the_ledger_stops_an_experiment_and_a_larger_budget_continues_it(pg_db: DbSettings, tmp_path: Path) -> None:
    async def body(s: Study) -> None:
        config = study_config("B1", **ONE)
        path = tmp_path / "ledger.jsonl"
        s.ledger = SpendLedger(path, config.limits.max_usd / 2)
        with pytest.raises(BudgetExhaustedError):
            await s.run(config)
        assert s.coder.calls == 0 and not path.exists()  # not even one run was started
        s.ledger = SpendLedger(path, config.limits.max_usd + RUN_OVERSHOOT_USD + 0.002)  # room for some runs
        with pytest.raises((BudgetExhaustedError, OutageError)):
            await s.run(config)
        assert 0 < s.ledger.spent() <= s.ledger.budget_usd
        s.ledger = SpendLedger(path, 100.0)
        await s.run(config)
        assert await rates(s, "scripted.b1-s3") == [0.5, 0.5]
        await assert_audited(s, "scripted.b1-s3")

    asyncio.run(with_study(pg_db, tmp_path, body))


def test_learning_stops_at_its_budget_and_later_checkpoints_reuse_the_last_result(
    pg_db: DbSettings, tmp_path: Path
) -> None:
    async def body(s: Study) -> None:
        config = study_config("B2", budget={"learning_usd": 0.001})  # less than one generation costs
        done = await s.run(config)
        results = await ExperimentLog(s.evaluator, "scripted.b2-s3").results()
        assert [r.reused_from for r in results] == [None, None, 1]
        assert results[1].learning_usd == results[2].learning_usd == done["scripted.b2-s3"]["learning_usd"] > 0.001
        assert done["scripted.b2-s3"]["exposures"] == 4 + 4  # one batch and one skill trial of two pairs
        assert any("learning budget spent" in line for line in s.log)
        await assert_audited(s, "scripted.b2-s3")

    asyncio.run(with_study(pg_db, tmp_path, body))


def test_the_books_must_cover_every_stored_run(pg_db: DbSettings, tmp_path: Path) -> None:
    async def body(s: Study) -> None:
        config = study_config("B0")
        services = s.services()
        services = dataclasses.replace(services, coder=s.coder)  # model calls that bypass the ledger
        manager = ExperimentManager(
            services, factories.v0_bundle(), study_tasks(), s.split, list(s.models.values()), progress=s.log.append
        )
        with pytest.raises(ExperimentError, match=r"stored runs cost .* but the ledger has only"):
            await manager.run(study_plan([config], s.split), [config], environment())

    asyncio.run(with_study(pg_db, tmp_path, body))


def test_grading_faults_are_neither_failures_nor_trial_evidence(pg_db: DbSettings, tmp_path: Path) -> None:
    async def body(s: Study) -> None:
        s.grader.faults = {"trial-1", "test-1"}
        await s.run(study_config("B2", **ONE))
        store = SkillStore(s.learner)
        (row,) = await rows(s, "SELECT id::text FROM core.skills")
        (trial,) = await store.trials(row.id)
        assert trial.decision.value == "rejected" and [p.task_id for p in trial.pairs] == ["trial-0"]
        first = (await ExperimentLog(s.evaluator, "scripted.b2-s3").results())[0]
        assert {e.task_id: e.attribution.value for e in first.evaluations}["test-1"] == "environment"
        assert await rates(s, "scripted.b2-s3") == [2 / 3, 2 / 3]
        assert s.grader.graded.count("test-1") == 3 * 2  # repeated twice at each checkpoint before giving up
        found = await assert_audited(s, "scripted.b2-s3")
        assert found["uncited_test_runs"] == 2 * 2  # the repeats

    asyncio.run(with_study(pg_db, tmp_path, body))


def test_a_changed_environment_or_a_second_process_is_refused(pg_db: DbSettings, tmp_path: Path) -> None:
    async def body(s: Study) -> None:
        configs = [study_config("B0"), study_config("B1", **ONE)]
        # B1 needs the same schedule to be a fair comparison, so shorten both
        configs[0] = study_config("B0", **ONE)
        plan = study_plan(configs, s.split)
        await s.manager().run(plan, configs, environment(), only=["b0-s3"])
        changed = environment(agent_image_id="rebuilt")
        # the other experiment of the study may not start in another environment either
        with pytest.raises(ExperimentError, match="differs from the rest of the study in agent_image_id"):
            await s.manager().run(plan, configs, changed, only=["b1-s3"])
        assert await value(s, "SELECT count(*) FROM sealed.experiments") == 1
        await s.manager().run(plan, configs, changed, only=["b1-s3"], accept_changes="image rebuilt after a CVE")
        (step,) = await rows(
            s, "SELECT experiment_id, payload FROM sealed.experiment_steps WHERE key = 'environment/1'"
        )
        assert step.experiment_id == "scripted.b1-s3"
        assert step.payload["changed"] == ["agent_image_id"] and "CVE" in step.payload["reason"]
        with pytest.raises(ExperimentError, match="not in the study plan"):
            await s.manager().run(plan, configs, environment(), only=["b9"])
        async with ExperimentLog(s.evaluator, "scripted.b0-s3").lock():
            with pytest.raises(ExperimentError, match="already running in another process"):
                await s.manager().run(plan, configs, environment(), only=["b0-s3"])
        calls = s.coder.calls
        await s.manager().run(plan, configs, environment(), only=["b0-s3"])  # finished: nothing runs again
        assert s.coder.calls == calls
        await assert_audited(s, "scripted.b1-s3")

    asyncio.run(with_study(pg_db, tmp_path, body))


def test_anything_the_plan_did_not_freeze_is_refused_before_a_run(pg_db: DbSettings, tmp_path: Path) -> None:
    async def body(s: Study) -> None:
        b0, b2 = study_config("B0"), study_config("B2")
        plan = study_plan([b0, b2], s.split)

        async def refused(p: StudyPlan, configs: list[ExperimentConfig], error: type[Exception], match: str) -> None:
            with pytest.raises(error, match=match):
                await s.manager().run(p, configs, environment())

        longer = b2.model_copy(update={"limits": b2.limits.model_copy(update={"max_steps": 99})})
        await refused(plan, [b0, longer], FairnessViolationError, "limits")
        await refused(plan, [b0], ExperimentError, "name different runs")
        both = [study_config(a, seed=4).model_copy(update={"name": f"{a.lower()}-s3"}) for a in ("B0", "B2")]
        await refused(plan, both, ExperimentError, "not the configuration the study plan froze")
        other = plan.model_copy(update={"split_digest": "sha256:" + "9" * 64})
        await refused(other, [b0, b2], ExperimentError, "another task split")
        other = plan.model_copy(update={"settings_digest": "sha256:" + "9" * 64})
        await refused(other, [b0, b2], ExperimentError, "other learning settings")
        swapped = plan.model_dump(mode="json")
        swapped["runs"][0]["arm"], swapped["runs"][1]["arm"] = "B2", "B0"
        await refused(StudyPlan.model_validate(swapped), [b0, b2], ExperimentError, "planned as")
        assert s.coder.calls == 0 and not s.ledger.path.exists()
        for table in ("core.trajectories", "sealed.trajectories", "sealed.experiments"):
            assert await value(s, f"SELECT count(*) FROM {table}") == 0

    asyncio.run(with_study(pg_db, tmp_path, body))
