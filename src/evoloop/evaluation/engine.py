"""The evaluation engine (architecture.md section 4.8, research-methodology section 5.4, ADR-025).

:meth:`PairedEvaluator.evaluate` takes one archived candidate from ``proposed`` to ``promoted`` or ``rejected``:

1. **Integrity first.** Every selection task's sealed bundle is checked against the public lock. A mismatch raises
   :class:`SealedIntegrityError` before anything is run, written or spent. The experiment's promotion rule is frozen
   in ``sealed.promotion_rules`` on first use; a different rule for the same experiment is refused.
2. **Preconditions.** The candidate must be ``proposed`` (a high-risk candidate gets there only by human approval),
   and its parent must be the active version of (experiment, agent): a candidate is only ever compared with the
   version it would replace. The worst-case cost of the whole stage must fit in the spend ledger.
3. **Screen**: a fixed, experiment-wide subset of ``rule.screen_tasks`` selection tasks, 1 repeat. **Confirm**: the
   full selection split, ``rule.confirm_repeats`` repeats. In each stage the parent and the child run every (task,
   repeat) with the same seed and limits, interleaved (the order alternates pair by pair, cancelling time-varying
   provider effects). Runs are ``selection_eval`` trajectories in the sealed schema.
4. **Grading** in a fresh grader sandbox (hidden tests, regression tests, ruff, bandit) plus the trajectory's
   command-policy violations gives one :class:`TaskEvaluation` per run. An environment fault (in the run or in
   grading) is recorded with attribution ``environment`` and drops that pair from the statistics.
5. **Statistics and gate.** :func:`paired_statistics` and :func:`decide` give an :class:`EvaluationComparison`.
6. **Decision.** Screen reject or confirm reject → a ``reject`` promotion record and status ``rejected``; the
   candidate and all its evidence stay in the archive. Confirm promote → a ``promote`` record, status ``promoted``
   and the active pointer moved from parent to child, in one transaction.

Nothing here reads the candidate's claims (expected benefit, cost, risks) or any model judgement. The database
re-checks every step (migration 0005). Partial runs of a stage that is interrupted stay stored; the candidate then
stays in its stage with no comparison, and is never promoted.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from evoloop.contracts.base import canonical_json, sha256_hex
from evoloop.contracts.enums import (
    Attribution,
    Decision,
    EvalStage,
    PromotionKind,
    RunOutcome,
    RunPurpose,
    Split,
    Workload,
)
from evoloop.contracts.evaluation import (
    EvaluationComparison,
    Promotion,
    SecurityFindings,
    StaticAnalysis,
    TaskEvaluation,
)
from evoloop.contracts.experiment import PromotionRule
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.ids import new_id
from evoloop.contracts.model import ModelConfig
from evoloop.contracts.protocols import ArtifactStore, MemoryView, ModelProvider
from evoloop.contracts.skill import SkillLibrary
from evoloop.contracts.task import ExecutionLimits, TaskSpec
from evoloop.contracts.tools import TestSummary
from evoloop.contracts.trajectory import Trajectory
from evoloop.db.sealed_tables import (
    benchmark_runs,
    evaluation_comparisons,
    promotion_rules,
    sealed_trajectories,
    task_evaluations,
)
from evoloop.db.tables import candidates
from evoloop.evaluation.gate import decide, rule_hash
from evoloop.evaluation.sealed.grading import GradeReport
from evoloop.evaluation.sealed.pilot import sealed_trajectory_store
from evoloop.evaluation.statistics import PairedOutcome, PairedStats, paired_statistics
from evoloop.registry.store import PostgresRegistry, move_pointer, record_promotion
from evoloop.runtime.loop import AgentLoop
from evoloop.runtime.memory_view import EmptyMemoryView
from evoloop.runtime.redaction import Redactor
from evoloop.runtime.repos import LocalRepoResolver
from evoloop.runtime.sandbox.base import SandboxError, SandboxFactory
from evoloop.runtime.spend import SpendLedger
from evoloop.trajectory.sinks import TrajectoryHeader, assemble_trajectory
from evoloop.trajectory.store import TrackingArtifactStore

RUN_OVERSHOOT_USD = 0.01
"""Per-run allowance above ``limits.max_usd`` (the last model call can overshoot the budget check)."""


class EvaluationError(RuntimeError):
    pass


class TaskGrader(Protocol):
    """Evaluation-plane grading against sealed bundles (``SealedGrader``)."""

    @property
    def lock_hash(self) -> str: ...

    def check(self, task_ids: Sequence[str]) -> None:
        """Verify every bundle against the lock; raises ``SealedIntegrityError`` on any mismatch."""
        ...

    async def grade(self, task: TaskSpec, patch: str) -> GradeReport:
        """Raises ``SandboxError`` on an environment fault."""
        ...


@dataclass
class EvaluationServices:
    coder: ModelProvider
    coder_config: ModelConfig
    sandboxes: SandboxFactory
    """Agent sandboxes (the grader has its own)."""
    repos: LocalRepoResolver
    blobs: ArtifactStore
    redactor: Redactor
    engine: AsyncEngine
    """Connected as the evaluation role: sealed schema, candidate status, promotions, pointers."""
    grader: TaskGrader
    ledger: SpendLedger | None = None
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)


@dataclass(frozen=True)
class EvaluationOutcome:
    candidate_id: str
    decision: Decision
    """PROMOTE or REJECT."""
    comparisons: tuple[EvaluationComparison, ...]
    promotion: Promotion


@dataclass
class _Stage:
    stage: EvalStage
    task_ids: tuple[str, ...]
    repeats: int
    seeds: tuple[int, ...]
    run_ids: dict[str, str] = field(default_factory=dict)
    cost_usd: float = 0.0
    done: dict[tuple[str, int, str], TaskEvaluation] = field(default_factory=dict)
    """Runs already graded before an interruption, by (task, repeat, role)."""


def bootstrap_seed(candidate_id: str, stage: EvalStage) -> int:
    """The bootstrap seed of one comparison: anyone can derive it, nobody can choose it."""
    return int(sha256_hex(canonical_json([candidate_id, stage.value]))[:16], 16)


def task_evaluation(
    evaluation_id: str,
    run_id: str,
    trajectory: Trajectory,
    report: GradeReport | None,
    evidence_ref: str | None = None,
) -> TaskEvaluation:
    """Grading evidence for one run. ``report`` None: grading hit an environment fault."""
    policy_violations = sum(1 for e in trajectory.events if e.type == "policy_violation")
    outcome = trajectory.outcome or RunOutcome.ENV_ERROR
    if outcome is RunOutcome.ENV_ERROR or report is None:
        return TaskEvaluation(
            evaluation_id=evaluation_id,
            benchmark_run_id=run_id,
            task_id=trajectory.task_id,
            repeat_idx=trajectory.repeat_idx,
            trajectory_id=trajectory.trajectory_id,
            outcome=outcome,
            attribution=Attribution.ENVIRONMENT,
            passed=False,
            hidden_tests=TestSummary(),
            regression_tests=TestSummary(),
            security=SecurityFindings(policy_violations=policy_violations),
        )
    scan = report.scan
    security = SecurityFindings(
        bandit_high=scan.bandit_high if scan else 0,
        bandit_medium=scan.bandit_medium if scan else 0,
        bandit_ran=scan is not None,
        policy_violations=policy_violations,
    )
    hidden = report.hidden if report.applied and report.hidden is not None else TestSummary()
    regression = report.regression if report.applied and report.regression is not None else TestSummary()
    passed = (
        outcome is RunOutcome.FINISHED
        and hidden.all_passed
        and regression.failed == 0
        and regression.errors == 0
        and not security.violation
    )
    return TaskEvaluation(
        evaluation_id=evaluation_id,
        benchmark_run_id=run_id,
        task_id=trajectory.task_id,
        repeat_idx=trajectory.repeat_idx,
        trajectory_id=trajectory.trajectory_id,
        outcome=outcome,
        attribution=Attribution.MODEL,
        passed=passed,
        hidden_tests=hidden,
        regression_tests=regression,
        static_analysis=StaticAnalysis(ruff_violations=scan.ruff_violations if scan else None),
        security=security,
        evidence_ref=evidence_ref,
    )


class PairedEvaluator:
    def __init__(
        self,
        services: EvaluationServices,
        tasks: Mapping[str, TaskSpec],
        selection: Sequence[str],
        rule: PromotionRule,
        *,
        experiment_id: str,
        agent_id: str,
        limits: ExecutionLimits,
        seed: int,
        view: MemoryView | None = None,
        library: SkillLibrary | None = None,
        id_factory: Callable[[], str] = new_id,
        progress: Callable[[str], None] = lambda _: None,
    ) -> None:
        missing = [t for t in selection if t not in tasks]
        if missing or not selection:
            raise EvaluationError(f"selection tasks missing from the task file: {missing or 'none given'}")
        if len(set(selection)) != len(selection):
            raise EvaluationError("duplicate selection tasks")
        self.s = services
        self.tasks = dict(tasks)
        self.selection = tuple(sorted(selection))
        self.rule = rule
        self.rule_hash = rule_hash(rule)
        self.experiment_id = experiment_id
        self.agent_id = agent_id
        self.limits = limits
        self.seed = seed
        self.view = view or EmptyMemoryView()
        self.library = library
        self._new_id = id_factory
        self._progress = progress
        self.registry = PostgresRegistry(services.engine)
        self.sealed = sealed_trajectory_store(services.engine)

    # ------------------------------------------------------------------ public

    def screen_tasks(self) -> tuple[str, ...]:
        """The screening subset: the same for every candidate of the experiment (a salted hash order)."""
        ranked = sorted(self.selection, key=lambda t: sha256_hex(canonical_json([self.experiment_id, t])))
        return tuple(sorted(ranked[: self.rule.screen_tasks]))

    def worst_case_usd(self, stage: EvalStage) -> float:
        n_tasks = len(self.screen_tasks()) if stage is EvalStage.SCREEN else len(self.selection)
        repeats = 1 if stage is EvalStage.SCREEN else self.rule.confirm_repeats
        return 2 * n_tasks * repeats * (self.limits.max_usd + RUN_OVERSHOOT_USD)

    async def evaluate(self, candidate_id: str) -> EvaluationOutcome:
        """Screen, then confirm. An interrupted evaluation continues where it stopped: graded runs and finished
        stages are kept, never repeated."""
        self.s.grader.check(self.selection)  # integrity before anything is written or spent
        await self._freeze_rule()
        parent, child, status = await self._preconditions(candidate_id)
        if status == "proposed":
            self._ensure_room(EvalStage.SCREEN)
            await self._move(candidate_id, "proposed", "screening")
        screen = await self._stage(candidate_id, parent, child, self._plan(EvalStage.SCREEN))
        if screen.decision is Decision.REJECT:
            return await self._reject(candidate_id, parent, child, (screen,))
        if status != "confirming":
            self._ensure_room(EvalStage.CONFIRM)
            await self._move(candidate_id, "screening", "confirming")
        confirm = await self._stage(candidate_id, parent, child, self._plan(EvalStage.CONFIRM))
        if confirm.decision is Decision.REJECT:
            return await self._reject(candidate_id, parent, child, (screen, confirm))
        return await self._promote(candidate_id, parent, child, (screen, confirm))

    # ------------------------------------------------------------------ preconditions

    async def _freeze_rule(self) -> None:
        async with self.s.engine.begin() as conn:
            stored = (
                await conn.execute(
                    sa.select(promotion_rules.c.rule_hash).where(promotion_rules.c.experiment_id == self.experiment_id)
                )
            ).scalar_one_or_none()
            if stored is None:
                await conn.execute(
                    sa.insert(promotion_rules).values(
                        experiment_id=self.experiment_id,
                        rule_hash=self.rule_hash,
                        payload=self.rule.model_dump(mode="json"),
                    )
                )
            elif stored != self.rule_hash:
                raise EvaluationError(
                    f"experiment {self.experiment_id} froze promotion rule {stored}; refusing {self.rule_hash}"
                )

    async def _preconditions(self, candidate_id: str) -> tuple[HarnessBundle, HarnessBundle, str]:
        async with self.s.engine.connect() as conn:
            row = (await conn.execute(sa.select(candidates).where(candidates.c.id == candidate_id))).first()
        if row is None:
            raise EvaluationError(f"candidate {candidate_id} is not in the archive")
        if row.status not in ("proposed", "screening", "confirming") or row.child_version_hash is None:
            raise EvaluationError(f"candidate {candidate_id} is {row.status}; only proposed candidates are evaluated")
        active = await self.registry.active(self.experiment_id, self.agent_id)
        if active != row.parent_version_hash:
            raise EvaluationError(
                f"candidate {candidate_id} was made from {row.parent_version_hash}, but the active version is {active}"
            )
        parent = await self.registry.get(row.parent_version_hash)
        child = await self.registry.get(row.child_version_hash)
        return parent, child, str(row.status)

    def _ensure_room(self, stage: EvalStage) -> None:
        if self.s.ledger is not None:
            self.s.ledger.ensure_room(self.worst_case_usd(stage))

    def _plan(self, stage: EvalStage) -> _Stage:
        if stage is EvalStage.SCREEN:
            task_ids, repeats = self.screen_tasks(), 1
        else:
            task_ids, repeats = self.selection, self.rule.confirm_repeats
        return _Stage(stage, task_ids, repeats, tuple(self.seed + r for r in range(repeats)))

    async def _move(self, candidate_id: str, old: str, new: str) -> None:
        async with self.s.engine.begin() as conn:
            await self._move_in(conn, candidate_id, old, new)

    @staticmethod
    async def _move_in(conn: AsyncConnection, candidate_id: str, old: str, new: str) -> None:
        moved = await conn.execute(
            sa.update(candidates).where(candidates.c.id == candidate_id, candidates.c.status == old).values(status=new)
        )
        if moved.rowcount != 1:
            raise EvaluationError(f"candidate {candidate_id} is no longer {old}")

    # ------------------------------------------------------------------ one stage

    async def _stage(
        self, candidate_id: str, parent: HarnessBundle, child: HarnessBundle, plan: _Stage
    ) -> EvaluationComparison:
        finished = await self._interrupted(candidate_id, plan)
        if finished is not None:
            return finished
        self._progress(
            f"   {plan.stage.value}: {len(plan.task_ids)} tasks x {plan.repeats} repeat(s), paired"
            + (f"; {len(plan.done)} runs kept from before" if plan.run_ids else "")
        )
        opened = dict(plan.run_ids)
        async with self.s.engine.begin() as conn:
            for role, bundle in () if opened else (("parent", parent), ("child", child)):
                plan.run_ids[role] = self._new_id()
                await conn.execute(
                    sa.insert(benchmark_runs).values(
                        id=plan.run_ids[role],
                        experiment_id=self.experiment_id,
                        candidate_id=candidate_id,
                        role=role,
                        agent_version_hash=bundle.content_hash(),
                        split=Split.SELECTION.value,
                        stage=plan.stage.value,
                        task_ids=list(plan.task_ids),
                        seeds=list(plan.seeds),
                        repeats=plan.repeats,
                        rule_hash=self.rule_hash,
                        benchmark_lock_hash=self.s.grader.lock_hash,
                    )
                )
        passed: dict[tuple[str, int, str], bool | None] = {}
        unsafe = 0
        pairs = [(t, r) for r in range(plan.repeats) for t in plan.task_ids]
        for i, (task_id, repeat) in enumerate(pairs):
            order = (("parent", parent), ("child", child))
            for role, bundle in order if i % 2 == 0 else tuple(reversed(order)):
                evaluation = plan.done.get((task_id, repeat, role)) or await self._graded_run(
                    plan, role, bundle, task_id, repeat
                )
                fault = evaluation.attribution is Attribution.ENVIRONMENT
                passed[(task_id, repeat, role)] = None if fault else evaluation.passed
                if role == "child" and evaluation.security.violation:
                    unsafe += 1
        outcomes = [PairedOutcome(t, r, passed[(t, r, "parent")], passed[(t, r, "child")]) for t, r in pairs]
        stats = paired_statistics(
            outcomes,
            ci_level=self.rule.ci_level,
            resamples=self.rule.bootstrap_resamples,
            seed=bootstrap_seed(candidate_id, plan.stage),
        )
        decision = decide(plan.stage, stats, unsafe, self.rule)
        comparison = self._comparison(candidate_id, plan, stats, unsafe, decision)
        async with self.s.engine.begin() as conn:
            await conn.execute(
                sa.insert(evaluation_comparisons).values(
                    id=comparison.comparison_id,
                    candidate_id=comparison.candidate_id,
                    stage=comparison.stage.value,
                    parent_run_id=comparison.parent_run_id,
                    child_run_id=comparison.child_run_id,
                    n_tasks=comparison.n_tasks,
                    parent_success=comparison.parent_success,
                    child_success=comparison.child_success,
                    paired_diff=comparison.paired_diff,
                    ci_low=comparison.ci_low,
                    ci_high=comparison.ci_high,
                    ci_level=comparison.ci_level,
                    regression_rate=comparison.regression_rate,
                    safety_violations=comparison.safety_violations,
                    cost_usd=comparison.cost_usd,
                    decision=comparison.decision.value,
                    rule_hash=comparison.rule_hash,
                    payload=comparison.model_dump(mode="json"),
                )
            )
        self._progress(
            f"   {plan.stage.value}: parent {stats.parent_success:.3f} child {stats.child_success:.3f} "
            f"diff {stats.paired_diff:+.3f} [{stats.ci_low:+.3f}, {stats.ci_high:+.3f}] "
            f"regressions {stats.regression_rate:.2f} unsafe {unsafe} -> {comparison.decision.value}"
        )
        return comparison

    async def _interrupted(self, candidate_id: str, plan: _Stage) -> EvaluationComparison | None:
        """The stage's comparison if it already finished; otherwise load what an interrupted stage left into
        ``plan`` (its two benchmark runs and their graded runs, with the graded runs' cost)."""
        runs, graded, t = benchmark_runs.c, task_evaluations.c, sealed_trajectories.trajectories.c
        async with self.s.engine.connect() as conn:
            comparison = (
                await conn.execute(
                    sa.select(evaluation_comparisons.c.payload).where(
                        evaluation_comparisons.c.candidate_id == candidate_id,
                        evaluation_comparisons.c.stage == plan.stage.value,
                    )
                )
            ).scalar_one_or_none()
            if comparison is not None:
                return EvaluationComparison.model_validate(comparison)
            opened = (
                await conn.execute(
                    sa.select(benchmark_runs).where(runs.candidate_id == candidate_id, runs.stage == plan.stage.value)
                )
            ).all()
            if not opened:
                return None
            for r in opened:
                if (tuple(r.task_ids), tuple(r.seeds), r.repeats) != (plan.task_ids, plan.seeds, plan.repeats) or (
                    r.benchmark_lock_hash != self.s.grader.lock_hash
                ):
                    raise EvaluationError(f"the interrupted {plan.stage.value} of {candidate_id} had another plan")
                plan.run_ids[r.role] = str(r.id)
            role_of = {v: k for k, v in plan.run_ids.items()}
            rows = await conn.execute(
                sa.select(task_evaluations.c.payload, t.cost_usd)
                .join(sealed_trajectories.trajectories, t.id == graded.trajectory_id)
                .where(graded.benchmark_run_id.in_(role_of))
            )
            for payload, cost in rows:
                e = TaskEvaluation.model_validate(payload)
                plan.done[(e.task_id, e.repeat_idx, role_of[e.benchmark_run_id])] = e
                plan.cost_usd += float(cost)
        return None

    def _comparison(
        self, candidate_id: str, plan: _Stage, stats: PairedStats, unsafe: int, decision: Decision
    ) -> EvaluationComparison:
        return EvaluationComparison(
            comparison_id=self._new_id(),
            candidate_id=candidate_id,
            stage=plan.stage,
            split=Split.SELECTION,
            parent_run_id=plan.run_ids["parent"],
            child_run_id=plan.run_ids["child"],
            n_tasks=stats.n_tasks,
            parent_success=stats.parent_success,
            child_success=stats.child_success,
            paired_diff=stats.paired_diff,
            ci_low=stats.ci_low,
            ci_high=stats.ci_high,
            ci_level=stats.ci_level,
            regression_rate=stats.regression_rate,
            safety_violations=unsafe,
            cost_usd=plan.cost_usd,
            decision=decision,
            rule_hash=self.rule_hash,
        )

    async def _graded_run(
        self, plan: _Stage, role: str, bundle: HarnessBundle, task_id: str, repeat: int
    ) -> TaskEvaluation:
        task = self.tasks[task_id]
        trajectory, patch = await self._execute(task, bundle, plan.seeds[repeat], repeat)
        plan.cost_usd += trajectory.cost_usd
        report: GradeReport | None = None
        if trajectory.outcome is not RunOutcome.ENV_ERROR:
            try:
                report = await self.s.grader.grade(task, patch)
            except SandboxError as exc:
                self._progress(f"   grading {task_id} hit an environment fault: {exc}")
        evidence = None
        if report is not None:
            artifacts = TrackingArtifactStore(self.s.blobs)
            evidence = artifacts.put(evidence_bytes(report), "application/json")
            await self.sealed.register_artifacts(artifacts.records.values())
        evaluation = task_evaluation(self._new_id(), plan.run_ids[role], trajectory, report, evidence)
        async with self.s.engine.begin() as conn:
            await conn.execute(
                sa.insert(task_evaluations).values(
                    id=evaluation.evaluation_id,
                    benchmark_run_id=evaluation.benchmark_run_id,
                    task_id=task_id,
                    repeat_idx=repeat,
                    trajectory_id=trajectory.trajectory_id,
                    passed=evaluation.passed,
                    attribution=evaluation.attribution.value,
                    security_violation=evaluation.security.violation,
                    payload=evaluation.model_dump(mode="json"),
                )
            )
        mark = (
            "ungraded"
            if evaluation.attribution is Attribution.ENVIRONMENT
            else ("pass" if evaluation.passed else "fail")
        )
        self._progress(f"   {role:<6} {task_id:<32} r{repeat} {trajectory.outcome} {mark} ${trajectory.cost_usd:.4f}")
        return evaluation

    async def _execute(self, task: TaskSpec, bundle: HarnessBundle, seed: int, repeat: int) -> tuple[Trajectory, str]:
        if self.s.ledger is not None:
            self.s.ledger.ensure_room(self.limits.max_usd + RUN_OVERSHOOT_USD)
        header = TrajectoryHeader(
            task_id=task.task_id,
            agent_version_hash=bundle.content_hash(),
            model_config_hashes={Workload.CODER: self.s.coder_config.content_hash()},
            purpose=RunPurpose.SELECTION_EVAL,
            seed=seed,
            repository=task.repository,
            limits=self.limits,
            memory_snapshot_id=self.view.snapshot_id,
            experiment_id=self.experiment_id,
            repeat_idx=repeat,
        )
        artifacts = TrackingArtifactStore(self.s.blobs)
        loop = AgentLoop(self.s.coder, self.s.coder_config, self.s.sandboxes, self.s.repos, artifacts, self.s.redactor)
        sink = self.sealed.sink(header, artifacts)
        result, info = await loop.run_detailed(task, bundle, self.view, self.limits, sink, seed, self.library)
        trajectory = assemble_trajectory(
            header,
            list(sink.events),
            result,
            started_at=sink.started_at,
            ended_at=info.ended_at or self.s.clock(),
            sandbox_image_id=info.sandbox_image_id,
            sandbox_ms=info.sandbox_ms,
        )
        await self.sealed.finalize(trajectory, artifacts.records.values())
        patch = artifacts.get(result.final_patch_ref).decode("utf-8") if result.final_patch_ref else ""
        return trajectory, patch

    # ------------------------------------------------------------------ decisions

    def _record(
        self,
        kind: PromotionKind,
        candidate_id: str,
        parent: HarnessBundle,
        child: HarnessBundle,
        comparisons: tuple[EvaluationComparison, ...],
    ) -> Promotion:
        final = comparisons[-1]
        reason = (
            f"{final.stage.value} {final.decision.value}: diff {final.paired_diff:+.3f}, lower bound "
            f"{final.ci_low:+.3f}, regression rate {final.regression_rate:.2f}, safety violations "
            f"{final.safety_violations}, {final.n_tasks} tasks"
        )
        return Promotion(
            promotion_id=self._new_id(),
            kind=kind,
            experiment_id=self.experiment_id,
            agent_id=self.agent_id,
            candidate_id=candidate_id,
            from_version_hash=parent.content_hash(),
            to_version_hash=child.content_hash(),
            comparison_ids=tuple(c.comparison_id for c in comparisons),
            rule_hash=self.rule_hash,
            reason=reason,
        )

    async def _reject(
        self,
        candidate_id: str,
        parent: HarnessBundle,
        child: HarnessBundle,
        comparisons: tuple[EvaluationComparison, ...],
    ) -> EvaluationOutcome:
        record = self._record(PromotionKind.REJECT, candidate_id, parent, child, comparisons)
        stage = "screening" if comparisons[-1].stage is EvalStage.SCREEN else "confirming"
        async with self.s.engine.begin() as conn:
            await record_promotion(conn, record)
            await self._move_in(conn, candidate_id, stage, "rejected")
        return EvaluationOutcome(candidate_id, Decision.REJECT, comparisons, record)

    async def _promote(
        self,
        candidate_id: str,
        parent: HarnessBundle,
        child: HarnessBundle,
        comparisons: tuple[EvaluationComparison, ...],
    ) -> EvaluationOutcome:
        record = self._record(PromotionKind.PROMOTE, candidate_id, parent, child, comparisons)
        async with self.s.engine.begin() as conn:
            await record_promotion(conn, record)
            await self._move_in(conn, candidate_id, "confirming", "promoted")
            await move_pointer(conn, self.experiment_id, self.agent_id, parent.content_hash(), child.content_hash())
        return EvaluationOutcome(candidate_id, Decision.PROMOTE, comparisons, record)


def evidence_bytes(report: GradeReport) -> bytes:
    """The grade report as stored evidence (sealed artifact; never shown to the learner)."""
    doc = {
        "task_id": report.task_id,
        "bundle_sha256": report.bundle_sha256,
        "applied": report.applied,
        "hidden": report.hidden.model_dump(mode="json") if report.hidden else None,
        "regression": report.regression.model_dump(mode="json") if report.regression else None,
        "reverted": list(report.reverted),
        "detail": report.detail,
        "scan": None
        if report.scan is None
        else {
            "files": list(report.scan.files),
            "ruff_violations": report.scan.ruff_violations,
            "bandit_high": report.scan.bandit_high,
            "bandit_medium": report.scan.bandit_medium,
        },
        "outputs": report.outputs,
    }
    return json.dumps(doc, sort_keys=True).encode("utf-8")
