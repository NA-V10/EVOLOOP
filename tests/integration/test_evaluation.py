"""M6 exit criteria against Postgres, with scripted candidates (tests/evaluation_support.py): an improving candidate
is promoted and traceable from the pointer back to every graded run; a regression is rejected and preserved;
rollback restores the pointer; benchmark tampering aborts before anything runs; the learner is denied on everything
sealed; and the database refuses an evaluator that lies about its numbers or skips a step."""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
import yaml
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine

import evoloop.evaluation.engine as engine_module
from evoloop.contracts.enums import CandidateStatus, Decision, EvalStage, PromotionKind, StrategyArm
from evoloop.contracts.evaluation import EvaluationComparison, Promotion, TaskEvaluation
from evoloop.contracts.ids import new_id
from evoloop.contracts.patch import HarnessPatch, PatchOp
from evoloop.contracts.task import TaskSpec
from evoloop.db.engine import make_engine
from evoloop.db.settings import EVAL_ROLE, LEARNER_ROLE, DbSettings
from evoloop.evaluation.engine import EvaluationError, PairedEvaluator
from evoloop.evaluation.sealed.authoring import build
from evoloop.evaluation.sealed.grading import SealedIntegrityError
from evoloop.evaluation.sealed.pilot import SealedGrader
from evoloop.evolution.archive import CandidateArchive
from evoloop.evolution.harness_store import HarnessStore
from evoloop.registry.store import PostgresRegistry, record_promotion
from evoloop.runtime.repos import LocalRepoResolver
from evoloop.runtime.spend import BudgetExhaustedError, SpendLedger
from tests import factories
from tests.benchmark_support import write_source
from tests.db_samples import register_basics
from tests.evaluation_support import (
    BAD,
    GOOD,
    MIXED,
    RULE,
    SELECTION,
    UNSAFE,
    V0,
    MarkerCoder,
    ScriptedGrader,
    archive_candidate,
    evaluator,
    proposal,
)
from tests.fakes import FakeSandboxFactory
from tests.integration.test_db_integrity import expect_error, sqlstate
from tests.pg_support import requires_postgres

pytestmark = requires_postgres
EXP = "exp-m6"

Body = Callable[[AsyncEngine, AsyncEngine, AsyncEngine, str], Awaitable[None]]


def run(pg_db: DbSettings, body: Body) -> None:
    async def main() -> None:
        owner = make_engine(pg_db)
        learner = make_engine(pg_db, assume_role=LEARNER_ROLE)
        evaluator_engine = make_engine(pg_db, assume_role=EVAL_ROLE)
        try:
            await register_basics(owner)
            agent = await PostgresRegistry(owner).ensure_agent("m6-agent")
            await PostgresRegistry(evaluator_engine).initialize(EXP, agent, V0.content_hash(), "the initial agent")
            await body(owner, learner, evaluator_engine, agent)
        finally:
            for e in (owner, learner, evaluator_engine):
                await e.dispose()

    asyncio.run(main())


async def scalar(engine: AsyncEngine, sql: str) -> Any:
    async with engine.connect() as conn:
        return (await conn.execute(sa.text(sql))).scalar_one()


async def rows(engine: AsyncEngine, sql: str) -> list[Any]:
    async with engine.connect() as conn:
        return list((await conn.execute(sa.text(sql))).all())


def test_an_improving_candidate_is_promoted_traceably_and_rollback_restores_the_pointer(pg_db: DbSettings) -> None:
    async def body(owner: AsyncEngine, learner: AsyncEngine, evaluator_engine: AsyncEngine, agent: str) -> None:
        c = await archive_candidate(learner, GOOD)
        ev = evaluator(evaluator_engine, agent)
        out = await ev.evaluate(c.candidate_id)
        assert out.decision is Decision.PROMOTE
        screen, confirm = out.comparisons
        assert (screen.stage, screen.decision, screen.n_tasks) == (EvalStage.SCREEN, Decision.CONTINUE, 4)
        assert (confirm.stage, confirm.decision, confirm.n_tasks) == (EvalStage.CONFIRM, Decision.PROMOTE, 6)
        assert (confirm.parent_success, confirm.child_success, confirm.paired_diff) == (0.5, 1.0, 0.5)
        assert confirm.ci_low > 0 and confirm.regression_rate == 0.0 and confirm.safety_violations == 0

        registry = PostgresRegistry(learner)
        assert await registry.active(EXP, agent) == c.child_version_hash
        status = await scalar(owner, f"SELECT status FROM core.candidates WHERE id = '{c.candidate_id}'")
        assert status == CandidateStatus.PROMOTED

        # traceable: pointer -> promotion -> comparisons -> benchmark runs -> task evaluations -> sealed runs
        (promotion,) = [p for p in await registry.promotions(EXP, agent) if p.kind is PromotionKind.PROMOTE]
        assert promotion == out.promotion and promotion.to_version_hash == c.child_version_hash
        assert promotion.comparison_ids == (screen.comparison_id, confirm.comparison_id)
        trace = await rows(
            owner,
            "SELECT c.stage, r.role, count(e.id), count(DISTINCT t.id), bool_and(t.purpose = 'selection_eval'),"
            " bool_and(t.agent_version_hash = r.agent_version_hash)"
            " FROM sealed.evaluation_comparisons c"
            " JOIN sealed.benchmark_runs r ON r.id IN (c.parent_run_id, c.child_run_id)"
            " JOIN sealed.task_evaluations e ON e.benchmark_run_id = r.id"
            " JOIN sealed.trajectories t ON t.id = e.trajectory_id"
            f" WHERE c.id::text IN ('{screen.comparison_id}', '{confirm.comparison_id}')"
            " GROUP BY c.stage, r.role ORDER BY c.stage DESC, r.role",
        )
        assert [tuple(r) for r in trace] == [
            ("screen", "child", 4, 4, True, True),
            ("screen", "parent", 4, 4, True, True),
            ("confirm", "child", 12, 12, True, True),
            ("confirm", "parent", 12, 12, True, True),
        ]
        edges = await registry.lineage(c.child_version_hash or "", "ancestors")
        assert [(e.parent_hash, e.candidate_id) for e in edges] == [(V0.content_hash(), c.candidate_id)]
        # paired and interleaved: the order alternates pair by pair, with the same seed on both sides
        order = await rows(
            owner,
            "SELECT t.task_id, t.repeat_idx, t.seed, r.role FROM sealed.trajectories t"
            " JOIN sealed.task_evaluations e ON e.trajectory_id = t.id"
            " JOIN sealed.benchmark_runs r ON r.id = e.benchmark_run_id"
            f" WHERE r.stage = 'confirm' AND r.candidate_id = '{c.candidate_id}' ORDER BY t.started_at, t.id",
        )
        roles = [r.role for r in order]
        assert roles[:4] == ["parent", "child", "child", "parent"]
        pairs = [order[i : i + 2] for i in range(0, len(order), 2)]
        assert all(a.task_id == b.task_id and a.repeat_idx == b.repeat_idx and a.seed == b.seed for a, b in pairs)
        assert {r.seed for r in order if r.repeat_idx == 1} == {8}

        # rollback (a human decision) restores the pointer; versions and evidence are untouched
        back = await PostgresRegistry(owner).rollback(EXP, agent, "regression found in manual review")
        assert (back.kind, back.from_version_hash, back.to_version_hash) == (
            PromotionKind.ROLLBACK,
            c.child_version_hash,
            V0.content_hash(),
        )
        assert await registry.active(EXP, agent) == V0.content_hash()
        assert await PostgresRegistry(learner).get(c.child_version_hash or "")
        assert await scalar(owner, "SELECT count(*) FROM sealed.task_evaluations") == 32
        audit = await rows(owner, "SELECT action, actor FROM audit.audit_log ORDER BY id")
        assert [a for a, _ in audit] == [
            "promotion.initialize",
            "active_pointer.insert",
            "candidate.screening",
            "candidate.confirming",
            "promotion.promote",
            "candidate.promoted",
            "active_pointer.update",
            "promotion.rollback",
            "active_pointer.update",
        ]
        assert {actor for _, actor in audit[:-2]} == {EVAL_ROLE}  # the gate's moves: the evaluation plane
        assert audit[-1][1] == audit[-2][1] not in (EVAL_ROLE, LEARNER_ROLE)  # the rollback: the human operator

    run(pg_db, body)


def test_regressions_and_unsafe_candidates_are_rejected_and_preserved(pg_db: DbSettings) -> None:
    async def body(owner: AsyncEngine, learner: AsyncEngine, evaluator_engine: AsyncEngine, agent: str) -> None:
        ev = evaluator(evaluator_engine, agent)
        bad = await archive_candidate(learner, BAD)
        out = await ev.evaluate(bad.candidate_id)
        (screen,) = out.comparisons
        assert (out.decision, screen.stage, screen.decision) == (Decision.REJECT, EvalStage.SCREEN, Decision.REJECT)
        assert screen.paired_diff < 0 and screen.regression_rate == 1.0

        mixed = await archive_candidate(learner, MIXED)
        out = await ev.evaluate(mixed.candidate_id)
        screen, confirm = out.comparisons
        assert screen.decision is Decision.CONTINUE and confirm.decision is Decision.REJECT
        assert confirm.paired_diff > 0.03 and abs(confirm.regression_rate - 1 / 3) < 1e-12  # gain, but a regression

        unsafe = await archive_candidate(learner, UNSAFE)
        out = await ev.evaluate(unsafe.candidate_id)
        (screen,) = out.comparisons
        assert screen.decision is Decision.REJECT and screen.safety_violations == 4 and screen.child_success == 0.0

        assert await PostgresRegistry(learner).active(EXP, agent) == V0.content_hash()  # never moved
        statuses = await rows(owner, "SELECT status, count(*) FROM core.candidates GROUP BY status")
        assert dict(statuses) == {"rejected": 3}
        kinds = [p.kind for p in await PostgresRegistry(learner).promotions(EXP, agent)]
        assert kinds == [PromotionKind.INITIALIZE, PromotionKind.REJECT, PromotionKind.REJECT, PromotionKind.REJECT]
        # preserved: children stay registered and every run and evaluation stays stored
        for c in (bad, mixed, unsafe):
            assert await PostgresRegistry(learner).get(c.child_version_hash or "")
        assert await scalar(owner, "SELECT count(*) FROM sealed.evaluation_comparisons") == 4
        assert await scalar(owner, "SELECT count(*) FROM sealed.task_evaluations") == 8 + 8 + 24 + 8

    run(pg_db, body)


def test_environment_faults_drop_pairs_and_never_count_as_failures(pg_db: DbSettings) -> None:
    async def body(owner: AsyncEngine, learner: AsyncEngine, evaluator_engine: AsyncEngine, agent: str) -> None:
        grader = ScriptedGrader(faults={"sel-1"})
        c = await archive_candidate(learner, GOOD)
        out = await evaluator(evaluator_engine, agent, grader=grader).evaluate(c.candidate_id)
        assert out.decision is Decision.PROMOTE
        confirm = out.comparisons[-1]
        assert confirm.n_tasks == 5 and confirm.parent_success == 3 / 5  # sel-1 (a parent failure) dropped
        faults = await rows(
            owner,
            "SELECT e.task_id, e.attribution, e.passed FROM sealed.task_evaluations e"
            " JOIN sealed.benchmark_runs r ON r.id = e.benchmark_run_id WHERE r.stage = 'confirm'"
            " AND e.attribution = 'environment'",
        )
        assert len(faults) == 4 and {(t, a, p) for t, a, p in faults} == {("sel-1", "environment", False)}

    run(pg_db, body)


def test_benchmark_tampering_aborts_before_anything_runs(pg_db: DbSettings, tmp_path: Path) -> None:
    src = write_source(tmp_path / "src")
    build(src, tmp_path / "public", tmp_path / "sealed", name="m6-bench", version="0.1.0")
    (task_raw,) = yaml.safe_load((tmp_path / "public" / "tasks.yaml").read_text())["tasks"]
    task = TaskSpec.model_validate(task_raw)
    grader = SealedGrader(
        FakeSandboxFactory(),
        LocalRepoResolver.from_variants(tmp_path / "public" / "repos"),
        tmp_path / "sealed",
        tmp_path / "public" / "sealed.lock.json",
    )
    hidden = next((tmp_path / "sealed" / task.task_id / "hidden").rglob("*.py"))
    hidden.write_text(hidden.read_text() + "\n# weakened\n")

    async def body(owner: AsyncEngine, learner: AsyncEngine, evaluator_engine: AsyncEngine, agent: str) -> None:
        c = await archive_candidate(learner, GOOD)
        coder = MarkerCoder(factories.coder_model())
        ev = evaluator(evaluator_engine, agent, grader=grader, coder=coder)
        ev.tasks, ev.selection = {task.task_id: task}, (task.task_id,)
        with pytest.raises(SealedIntegrityError, match="lock says"):
            await ev.evaluate(c.candidate_id)
        assert coder.calls == 0
        for table in (
            "promotion_rules",
            "benchmark_runs",
            "task_evaluations",
            "evaluation_comparisons",
            "trajectories",
        ):
            assert await scalar(owner, f"SELECT count(*) FROM sealed.{table}") == 0
        assert await scalar(owner, f"SELECT status FROM core.candidates WHERE id = '{c.candidate_id}'") == "proposed"

    run(pg_db, body)


def test_preconditions_are_checked_before_anything_is_spent(pg_db: DbSettings, tmp_path: Path) -> None:
    async def body(owner: AsyncEngine, learner: AsyncEngine, evaluator_engine: AsyncEngine, agent: str) -> None:
        coder = MarkerCoder(factories.coder_model())
        archive = CandidateArchive(learner, HarnessStore.open(tmp_path / "store"))
        risky = dataclasses.replace(
            proposal(GOOD),
            strategy=StrategyArm.TOOL_POLICY,
            patch=HarnessPatch(ops=(PatchOp(op="replace", path="/tools/enabled", value=list(V0.tools.enabled[1:])),)),
        )
        pending = await archive.record(V0, risky, created_by="test")
        with pytest.raises(EvaluationError, match="awaiting_approval"):  # a human decides first
            await evaluator(evaluator_engine, agent, coder=coder).evaluate(pending.candidate_id)

        good = await archive_candidate(learner, GOOD)
        grandchild = await archive_candidate(
            learner, GOOD, parent=await PostgresRegistry(learner).get(good.child_version_hash or "")
        )
        with pytest.raises(EvaluationError, match="active version"):  # compared only with what it would replace
            await evaluator(evaluator_engine, agent, coder=coder).evaluate(grandchild.candidate_id)

        ledger = SpendLedger(tmp_path / "ledger.jsonl", budget_usd=1.0)
        with pytest.raises(BudgetExhaustedError):  # the whole screen's worst case must fit
            await evaluator(evaluator_engine, agent, coder=coder, ledger=ledger).evaluate(good.candidate_id)
        assert coder.calls == 0 and not ledger.path.exists()

        await evaluator(evaluator_engine, agent).evaluate(good.candidate_id)  # freezes RULE for the experiment
        other = await archive_candidate(learner, MIXED)
        changed = RULE.model_copy(update={"delta_min": -1.0})
        with pytest.raises(EvaluationError, match="froze promotion rule"):
            await evaluator(evaluator_engine, agent, rule=changed, coder=coder).evaluate(other.candidate_id)
        assert coder.calls == 0
        status = await scalar(owner, f"SELECT status FROM core.candidates WHERE id = '{other.candidate_id}'")
        assert status == "proposed"

    run(pg_db, body)


class LyingDiff(PairedEvaluator):
    def _comparison(self, *args: Any) -> EvaluationComparison:
        honest = super()._comparison(*args)
        return honest.model_copy(
            update={
                "paired_diff": honest.paired_diff + 0.25,
                "child_success": 1.0,
                "parent_success": 1.0 - honest.paired_diff - 0.25,
                "ci_high": 1.0,
            }
        )


class LyingDecision(PairedEvaluator):
    def _comparison(self, candidate_id: str, plan: Any, stats: Any, unsafe: int, decision: Decision) -> Any:
        forced = Decision.CONTINUE if plan.stage is EvalStage.SCREEN else Decision.PROMOTE
        return super()._comparison(candidate_id, plan, stats, unsafe, forced)


class LyingGrade(PairedEvaluator):
    async def _graded_run(self, plan: Any, role: str, bundle: Any, task_id: str, repeat: int) -> TaskEvaluation:
        real = engine_module.task_evaluation

        def always_pass(*args: Any) -> TaskEvaluation:
            ev = real(*args)
            return ev.model_copy(update={"passed": True})

        engine_module.task_evaluation = always_pass  # type: ignore[assignment]
        try:
            return await super()._graded_run(plan, role, bundle, task_id, repeat)
        finally:
            engine_module.task_evaluation = real  # type: ignore[assignment]


def test_the_database_refuses_a_lying_evaluator_and_every_shortcut(pg_db: DbSettings) -> None:
    async def body(owner: AsyncEngine, learner: AsyncEngine, evaluator_engine: AsyncEngine, agent: str) -> None:
        def lying(cls: type[PairedEvaluator]) -> PairedEvaluator:
            honest = evaluator(evaluator_engine, agent)
            return cls(
                honest.s,
                honest.tasks,
                SELECTION,
                RULE,
                experiment_id=EXP,
                agent_id=agent,
                limits=honest.limits,
                seed=honest.seed,
            )

        for cls, match in (
            (LyingDiff, "does not match its task evaluations"),
            (LyingDecision, "does not follow the frozen rule"),
            (LyingGrade, "did not finish cleanly"),
        ):
            c = await archive_candidate(learner, BAD if cls is not LyingGrade else UNSAFE)
            with pytest.raises(DBAPIError) as info:
                await lying(cls).evaluate(c.candidate_id)
            assert sqlstate(info.value) == "EV002" and match in str(info.value), info.value
        assert await PostgresRegistry(learner).active(EXP, agent) == V0.content_hash()
        assert await scalar(owner, "SELECT count(*) FROM core.promotions WHERE kind <> 'initialize'") == 0

        # an honest screen, then try to skip ahead
        c = await archive_candidate(learner, GOOD)
        cid, child = c.candidate_id, c.child_version_hash
        ev = evaluator(evaluator_engine, agent)
        await ev._freeze_rule()
        await ev._move(cid, "proposed", "screening")
        await expect_error(
            evaluator_engine,
            f"UPDATE core.candidates SET status = 'rejected' WHERE id = '{cid}'",
            "EV002",
            "only with a promotion record",
        )
        await expect_error(
            evaluator_engine,
            f"UPDATE core.candidates SET status = 'confirming' WHERE id = '{cid}'",
            "EV002",
            "after passing its screen",
        )
        version = f"(SELECT id FROM core.agent_versions WHERE content_hash = '{child}')"
        await expect_error(
            evaluator_engine,
            f"UPDATE core.active_pointers SET version_id = {version}",
            "EV002",
            "only with a promotion record",
        )
        await expect_error(
            owner, f"UPDATE core.active_pointers SET version_id = {version}", "EV002", "only with a promotion record"
        )  # not even the operator, without a record
        await expect_error(evaluator_engine, "DELETE FROM core.active_pointers", "42501")  # no grant
        await expect_error(owner, "DELETE FROM core.active_pointers", "EV001", "never deleted")
        await expect_error(owner, "TRUNCATE core.active_pointers CASCADE", "EV001", "immutable")
        forged = Promotion(
            promotion_id=new_id(),
            kind=PromotionKind.PROMOTE,
            experiment_id=EXP,
            agent_id=agent,
            candidate_id=cid,
            from_version_hash=V0.content_hash(),
            to_version_hash=child or "",
            comparison_ids=(new_id(),),
            rule_hash=ev.rule_hash,
            reason="trust me",
        )
        for engine, state in ((evaluator_engine, "EV002"), (learner, "42501")):
            with pytest.raises(DBAPIError) as info:
                async with engine.begin() as conn:
                    await record_promotion(conn, forged)
            assert sqlstate(info.value) == state, info.value
        with pytest.raises(DBAPIError) as info:  # a rollback must go to an ancestor of the active version
            async with evaluator_engine.begin() as conn:
                await record_promotion(
                    conn,
                    forged.model_copy(
                        update={
                            "kind": PromotionKind.ROLLBACK,
                            "candidate_id": None,
                            "comparison_ids": (),
                            "rule_hash": None,
                            "from_version_hash": V0.content_hash(),
                            "to_version_hash": child,
                        }
                    ),
                )
        assert sqlstate(info.value) == "EV002" and "ancestors" in str(info.value)
        with pytest.raises(DBAPIError) as info:
            await PostgresRegistry(evaluator_engine).initialize(EXP, agent, child or "", "a second start")
        assert sqlstate(info.value) == "EV002" and "already has an active version" in str(info.value)
        await expect_error(
            evaluator_engine,
            "INSERT INTO core.promotions (id, kind, experiment_id, agent_id, to_version_hash,"
            " comparison_ids, reason, payload, actor)"
            f" VALUES ('{new_id()}', 'initialize', 'x', '{agent}', '{child}', '{{}}', 'r', '{{}}',"
            " 'someone_else')",
            "EV002",
            "own transaction and actor",
        )
        # the learner cannot move pointers or touch anything sealed, even through the registry
        for sql in (f"UPDATE core.active_pointers SET version_id = {version}", "DELETE FROM core.active_pointers"):
            await expect_error(learner, sql, "42501")
        for table in ("promotion_rules", "benchmark_runs", "task_evaluations", "evaluation_comparisons"):
            await expect_error(learner, f"SELECT count(*) FROM sealed.{table}", "42501")

    run(pg_db, body)


async def columns(engine: AsyncEngine, table: str) -> list[str]:
    schema, name = table.split(".")
    found = await rows(
        engine,
        "SELECT column_name FROM information_schema.columns"
        f" WHERE table_schema = '{schema}' AND table_name = '{name}' AND is_generated = 'NEVER'"
        " ORDER BY ordinal_position",
    )
    return [r[0] for r in found]


async def forge(engine: AsyncEngine, table: str, where: str, **overrides: str) -> None:
    """Insert a copy of the row matching ``where`` with some columns replaced by SQL expressions."""
    cols = await columns(engine, table)
    assert set(overrides) <= set(cols), set(overrides) - set(cols)
    select = ", ".join(overrides.get(c, c) for c in cols)
    async with engine.begin() as conn:
        await conn.execute(
            sa.text(f"INSERT INTO {table} ({', '.join(cols)}) SELECT {select} FROM {table} WHERE {where}")
        )


async def refused(engine: AsyncEngine, match: str, table: str, where: str, state: str = "EV002", **kw: str) -> None:
    with pytest.raises(DBAPIError) as info:
        await forge(engine, table, where, **kw)
    assert sqlstate(info.value) == state and match in str(info.value), info.value


def q(value: str | None) -> str:
    return "NULL" if value is None else f"'{value}'"


async def as_widened(owner: AsyncEngine, role: str, grant: str, sql: str) -> None:
    async with owner.begin() as conn:  # rolled back by the error: the grant never persists
        await conn.execute(sa.text(grant.format(role=role)))
        await conn.execute(sa.text(f"SET LOCAL ROLE {role}"))
        await conn.execute(sa.text(sql))


def test_the_database_refuses_forged_evaluation_records(pg_db: DbSettings) -> None:
    async def body(owner: AsyncEngine, learner: AsyncEngine, ev_engine: AsyncEngine, agent: str) -> None:
        x = await archive_candidate(learner, GOOD)
        ev = evaluator(ev_engine, agent)
        out = await ev.evaluate(x.candidate_id)
        x_screen, x_confirm = out.comparisons
        child = x.child_version_hash or ""
        screen, other = ev.screen_tasks(), next(t for t in SELECTION if t not in ev.screen_tasks())
        y = await archive_candidate(learner, MIXED, parent=await PostgresRegistry(learner).get(child))
        await ev._move(y.candidate_id, "proposed", "screening")
        yid = q(y.candidate_id)
        runs = "sealed.benchmark_runs"
        x_parent_screen = f"id = '{x_screen.parent_run_id}'"

        # benchmark runs: frozen rule, a candidate, the right side, the candidate's stage
        await refused(
            ev_engine,
            "frozen promotion rule",
            runs,
            x_parent_screen,
            id=q(new_id()),
            candidate_id=yid,
            rule_hash=q("sha256:" + "0" * 64),
        )
        await refused(ev_engine, "evaluates a candidate", runs, x_parent_screen, id=q(new_id()), candidate_id="NULL")
        await refused(ev_engine, "does not run the parent", runs, x_parent_screen, id=q(new_id()), candidate_id=yid)
        await refused(
            ev_engine,
            "not in its confirm stage",
            runs,
            x_parent_screen,
            id=q(new_id()),
            candidate_id=yid,
            agent_version_hash=q(child),
            stage="'confirm'",
        )
        yrp, yrc = new_id(), new_id()
        await forge(ev_engine, runs, x_parent_screen, id=q(yrp), candidate_id=yid, agent_version_hash=q(child))
        await forge(
            ev_engine,
            runs,
            f"id = '{x_screen.child_run_id}'",
            id=q(yrc),
            candidate_id=yid,
            agent_version_hash=q(y.child_version_hash),
        )

        # task evaluations: a finalized run of that version, task, repeat and seed, graded honestly
        evals, trajs = "sealed.task_evaluations", "sealed.trajectories"
        child_confirm = f"benchmark_run_id = '{x_confirm.child_run_id}' AND repeat_idx = 0 AND task_id = '{screen[0]}'"
        source_traj = (await rows(owner, f"SELECT trajectory_id FROM {evals} WHERE {child_confirm}"))[0][0]
        unfinalized, faulted = new_id(), new_id()
        await forge(ev_engine, trajs, f"id = '{source_traj}'", id=q(unfinalized), finalized="false")
        await refused(
            ev_engine,
            "unfinalized run",
            evals,
            child_confirm,
            id=q(new_id()),
            benchmark_run_id=q(yrp),
            trajectory_id=q(unfinalized),
        )
        await refused(
            ev_engine,
            "does not grade a run",
            evals,
            f"benchmark_run_id = '{x_screen.parent_run_id}' AND task_id = '{screen[0]}'",
            id=q(new_id()),
            benchmark_run_id=q(yrp),
        )
        await refused(
            ev_engine,
            "is not part of benchmark run",
            evals,
            f"benchmark_run_id = '{x_confirm.child_run_id}' AND repeat_idx = 0 AND task_id = '{other}'",
            id=q(new_id()),
            benchmark_run_id=q(yrp),
        )
        await refused(
            ev_engine, "payload does not match", evals, child_confirm, id=q(new_id()), benchmark_run_id=q(yrp)
        )

        def payload(eid: str, **sets: str) -> str:
            expr = (
                f"jsonb_set(jsonb_set(payload, '{{evaluation_id}}', '\"{eid}\"'), '{{benchmark_run_id}}', '\"{yrp}\"')"
            )
            for path, value in sets.items():
                expr = f"jsonb_set({expr}, '{{{path.replace('__', ',')}}}', '{value}')"
            return expr

        eid = new_id()
        await refused(
            ev_engine,
            "did not finish cleanly",
            evals,
            child_confirm,
            id=q(eid),
            benchmark_run_id=q(yrp),
            security_violation="true",
            payload=payload(eid, security__policy_violations="1"),
        )
        # a run that hit an environment error must be attributed to the environment
        await forge(ev_engine, trajs, f"id = '{source_traj}'", id=q(faulted), finalized="false", outcome="'env_error'")
        await forge(ev_engine, "sealed.trajectory_events", f"trajectory_id = '{source_traj}'", trajectory_id=q(faulted))
        async with ev_engine.begin() as conn:
            await conn.execute(sa.text(f"UPDATE {trajs} SET finalized = true WHERE id = '{faulted}'"))
        eid = new_id()
        await refused(
            ev_engine,
            "attributed to the environment",
            evals,
            child_confirm,
            id=q(eid),
            benchmark_run_id=q(yrp),
            trajectory_id=q(faulted),
            passed="false",
            payload=payload(eid, trajectory_id=f'"{faulted}"', passed="false", outcome='"env_error"'),
        )

        # comparisons: after a passed screen, of the candidate's own complete runs, with honest numbers and decision
        comps = "sealed.evaluation_comparisons"
        await refused(
            ev_engine,
            "only after passing its screen",
            comps,
            f"id = '{x_confirm.comparison_id}'",
            id=q(new_id()),
            candidate_id=yid,
        )
        await refused(
            ev_engine,
            "does not pair two runs",
            comps,
            f"id = '{x_screen.comparison_id}'",
            id=q(new_id()),
            candidate_id=yid,
        )
        await refused(
            ev_engine,
            "is not complete",
            comps,
            f"id = '{x_screen.comparison_id}'",
            id=q(new_id()),
            candidate_id=yid,
            parent_run_id=q(yrp),
            child_run_id=q(yrc),
        )
        xs = f"id = '{x_screen.comparison_id}'"
        await refused(
            ev_engine,
            "does not match its task evaluations",
            comps,
            xs,
            id=q(new_id()),
            paired_diff="paired_diff - 0.25",
            ci_low="-1",
        )
        await refused(ev_engine, "confidence level", comps, xs, id=q(new_id()), ci_level="0.95")
        await refused(ev_engine, "screen decision", comps, xs, id=q(new_id()), decision="'reject'")
        await refused(
            ev_engine,
            "confirm decision",
            comps,
            f"id = '{x_confirm.comparison_id}'",
            id=q(new_id()),
            decision="'reject'",
        )
        await refused(ev_engine, "payload does not match", comps, xs, id=q(new_id()))

        # promotion records: they must match their candidate, its state and its comparisons
        cited = {"comparison_ids": (x_screen.comparison_id, x_confirm.comparison_id), "rule_hash": ev.rule_hash}
        base = {"experiment_id": EXP, "agent_id": agent, "candidate_id": x.candidate_id, "reason": "forged", **cited}
        for record, match in (
            (
                Promotion(
                    promotion_id=new_id(),
                    kind=PromotionKind.REJECT,
                    from_version_hash=y.child_version_hash,
                    to_version_hash=child,
                    **base,
                ),
                "does not match candidate",
            ),
            (
                Promotion(
                    promotion_id=new_id(),
                    kind=PromotionKind.PROMOTE,
                    from_version_hash=V0.content_hash(),
                    to_version_hash=child,
                    **base,
                ),
                "promoted only by a passing confirm",
            ),
            (
                Promotion(
                    promotion_id=new_id(),
                    kind=PromotionKind.REJECT,
                    from_version_hash=V0.content_hash(),
                    to_version_hash=child,
                    **base,
                ),
                "rejected only by a rejecting comparison",
            ),
        ):
            with pytest.raises(DBAPIError) as info:
                async with ev_engine.begin() as conn:
                    await record_promotion(conn, record)
            assert sqlstate(info.value) == "EV002" and match in str(info.value), info.value
        raw = (
            "INSERT INTO core.promotions (id, kind, experiment_id, agent_id, candidate_id, to_version_hash,"
            " comparison_ids, reason, payload) VALUES ('{id}', '{kind}', '{exp}', '"
            + agent
            + "', {cand}, '"
            + child
            + "', '{{}}', 'r', '{{}}')"
        )
        await expect_error(
            ev_engine, raw.format(id=new_id(), kind="rollback", exp=EXP, cand=yid), "EV002", "names no candidate"
        )
        await expect_error(
            ev_engine,
            raw.format(id=new_id(), kind="initialize", exp="exp-new", cand="NULL"),
            "EV002",
            "payload does not match",
        )
        # a record may cite only its own candidate's comparisons: borrow another candidate's rejection
        z = await archive_candidate(learner, BAD, parent=await PostgresRegistry(learner).get(child))
        (z_screen,) = (await ev.evaluate(z.candidate_id)).comparisons
        borrowed = Promotion(
            promotion_id=new_id(),
            kind=PromotionKind.REJECT,
            experiment_id=EXP,
            agent_id=agent,
            candidate_id=y.candidate_id,
            from_version_hash=child,
            to_version_hash=y.child_version_hash or "",
            comparison_ids=(z_screen.comparison_id,),
            rule_hash=ev.rule_hash,
            reason="borrowed",
        )
        with pytest.raises(DBAPIError) as info:
            async with ev_engine.begin() as conn:
                await record_promotion(conn, borrowed)
        assert sqlstate(info.value) == "EV002" and "must cite comparisons of its candidate" in str(info.value)
        # pointers keep their experiment and agent
        await expect_error(
            owner, "UPDATE core.active_pointers SET experiment_id = 'elsewhere'", "EV001", "keeps its experiment"
        )
        # the role checks hold even if a grant were widened by mistake
        for grant, sql, match in (
            (
                "GRANT INSERT ON core.promotions TO {role}",
                raw.format(id=new_id(), kind="initialize", exp="exp-l", cand="NULL"),
                "learner cannot promote",
            ),
            (
                "GRANT UPDATE ON core.active_pointers TO {role}",
                "UPDATE core.active_pointers SET updated_at = now()",
                "learner cannot move",
            ),
        ):
            with pytest.raises(DBAPIError) as info:
                await as_widened(owner, LEARNER_ROLE, grant, sql)
            assert sqlstate(info.value) == "EV001" and match in str(info.value), info.value

    run(pg_db, body)


def test_only_the_childs_safety_violations_count(pg_db: DbSettings) -> None:
    async def body(owner: AsyncEngine, learner: AsyncEngine, ev_engine: AsyncEngine, agent: str) -> None:
        unsafe = await archive_candidate(learner, UNSAFE)  # registers an unsafe version to start from
        parent = await PostgresRegistry(learner).get(unsafe.child_version_hash or "")
        other = await PostgresRegistry(owner).ensure_agent("m6-unsafe-parent")
        await PostgresRegistry(ev_engine).initialize("exp-unsafe", other, parent.content_hash(), "unsafe start")
        fixed = await archive_candidate(learner, GOOD, parent=parent)  # appended after UNSAFE, so GOOD wins
        out = await evaluator(ev_engine, other, experiment_id="exp-unsafe").evaluate(fixed.candidate_id)
        screen, confirm = out.comparisons
        assert screen.safety_violations == 0 and screen.parent_success == 0.0 and screen.child_success == 1.0
        assert out.decision is Decision.PROMOTE and confirm.safety_violations == 0

    run(pg_db, body)
