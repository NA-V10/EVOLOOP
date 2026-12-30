"""Canonical example instances of every data contract (used by round-trip, strictness and schema tests).

Top-level composites are built here; nested contracts are harvested from them by ``collect_instances``.
A coverage test fails if a contract type in ``evoloop.contracts`` has no example instance.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from evoloop.benchmark.splits import assign_splits
from evoloop.contracts.base import Contract
from evoloop.contracts.benchmark import BenchmarkManifest, SplitSpec
from evoloop.contracts.candidate import Candidate
from evoloop.contracts.enums import (
    AnalyzerSource,
    Attribution,
    Decision,
    EvalStage,
    ExperienceKind,
    FailureCategory,
    MemoryType,
    PromotionKind,
    ProvenanceSource,
    RiskLevel,
    RunOutcome,
    RunPurpose,
    SelectorAlgorithm,
    SkillValidationStatus,
    Split,
    StrategyArm,
    Workload,
)
from evoloop.contracts.evaluation import (
    EvaluationComparison,
    EvaluationRequest,
    Promotion,
    SecurityFindings,
    StaticAnalysis,
    TaskEvaluation,
)
from evoloop.contracts.events import (
    ContextRetrieved,
    ErrorEncountered,
    FileModified,
    ModelCalled,
    PlanCreated,
    PolicyViolation,
    RecoveryAttempted,
    SkillInvoked,
    TaskCompleted,
    TaskReceived,
    TestExecuted,
    TestResultReceived,
    ToolInvoked,
    ToolResponseReceived,
    ToolSelected,
)
from evoloop.contracts.experience import EvidenceRef, Experience
from evoloop.contracts.experiment import ExperimentConfig, RewardConfig, SelectorConfig
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.memory import (
    Applicability,
    EpisodicMemoryItem,
    ImprovementMemoryItem,
    MemorySnapshot,
    ProceduralMemoryItem,
    RetrievalQuery,
    RetrievalResult,
    RetrievedItem,
    SemanticKnowledgeItem,
)
from evoloop.contracts.meta import LearningContext, LearningPolicyRecord, StrategyChoice
from evoloop.contracts.metrics import (
    FailureObservation,
    MetricsSnapshot,
    MetricValue,
    SkillRetrievalObservation,
    TaskOutcome,
)
from evoloop.contracts.model import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ModelConfig,
    ToolCallRequest,
    ToolSchema,
    Usage,
)
from evoloop.contracts.patch import HarnessPatch, PatchOp
from evoloop.contracts.skill import (
    ProvenanceRef,
    Skill,
    SkillLibrary,
    SkillStep,
    SkillTrial,
    SkillTrigger,
    TrialPair,
    TrialRule,
)
from evoloop.contracts.study import CheckpointResult, Contrast, EnvironmentManifest, PlannedRun, StudyPlan
from evoloop.contracts.task import ExecutionLimits, RepositoryRef, TaskSpec
from evoloop.contracts.tools import TestSummary, ToolCall, ToolResult
from evoloop.contracts.trajectory import RunResult, Trajectory
from evoloop.evaluation.reward import issue_reward
from evoloop.experiments.catalog import load_yaml_contract
from evoloop.meta.bandit import initial_state

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
DUMMY_MANIFEST = ROOT / "benchmarks" / "evobench" / "manifest.dummy.yaml"
EXAMPLE_EXPERIMENTS = CONFIGS / "experiments" / "examples"

T0 = datetime(2026, 12, 26, 12, 0, 0, tzinfo=UTC)
H = "sha256:" + "ab" * 32  # placeholder content hash
H2 = "sha256:" + "cd" * 32


def ts(seconds: int) -> datetime:
    return T0 + timedelta(seconds=seconds)


def v0_bundle() -> HarnessBundle:
    return load_yaml_contract(CONFIGS / "harness" / "v0.yaml", HarnessBundle)


def coder_model() -> ModelConfig:
    return load_yaml_contract(CONFIGS / "models" / "fake-coder.yaml", ModelConfig)


def dummy_manifest() -> BenchmarkManifest:
    return load_yaml_contract(DUMMY_MANIFEST, BenchmarkManifest)


def example_experiment(baseline: str) -> ExperimentConfig:
    return load_yaml_contract(EXAMPLE_EXPERIMENTS / f"{baseline.lower()}.yaml", ExperimentConfig)


def limits() -> ExecutionLimits:
    return ExecutionLimits(max_steps=40, max_tokens=200_000, wall_seconds=600, max_usd=0.5)


def task_spec() -> TaskSpec:
    return TaskSpec(
        task_id="repo00-t00",
        benchmark="evobench-dummy",
        benchmark_version="0.0.0",
        repository=RepositoryRef(name="repo00", commit="0000001"),
        family="bugfix",
        statement_md="`parse_range('1-3')` returns `[1, 2]`; it should include the upper bound.",
        visible_test_command=("pytest", "-q", "tests/test_ranges.py"),
        visible_test_paths=("tests/test_ranges.py",),
        tags=("off-by-one",),
    )


def trajectory() -> Trajectory:
    tid = "traj-1"
    usage = Usage(prompt_tokens=1200, completion_tokens=150, cached_tokens=200, reasoning_tokens=40)
    events = [
        TaskReceived(trajectory_id=tid, seq=0, ts=ts(0), task_id="repo00-t00", agent_version_hash=H),
        ContextRetrieved(trajectory_id=tid, seq=1, ts=ts(1), retrieval_id="ret-1", item_ids=("mem-1",)),
        PlanCreated(trajectory_id=tid, seq=2, ts=ts(2), steps=("Read ranges.py", "Fix bound", "Run tests")),
        ToolSelected(
            trajectory_id=tid,
            seq=3,
            ts=ts(3),
            call_id="c1",
            tool="read_file",
            rationale="Inspect the implementation of parse_range.",
        ),
        ToolInvoked(
            trajectory_id=tid,
            seq=4,
            ts=ts(4),
            call_id="c1",
            tool="read_file",
            arguments_preview='{"path": "src/ranges.py"}',
        ),
        ToolResponseReceived(trajectory_id=tid, seq=5, ts=ts(5), call_id="c1", exit_code=0, output_ref=H2),
        FileModified(
            trajectory_id=tid, seq=6, ts=ts(6), path="src/ranges.py", diff_ref=H2, lines_added=1, lines_removed=1
        ),
        TestExecuted(trajectory_id=tid, seq=7, ts=ts(7), command=("pytest", "-q")),
        TestResultReceived(trajectory_id=tid, seq=8, ts=ts(8), passed=4, failed=1, errors=0),
        ErrorEncountered(trajectory_id=tid, seq=9, ts=ts(9), source="tool", message="AssertionError in test_bounds"),
        RecoveryAttempted(trajectory_id=tid, seq=10, ts=ts(10), strategy="Re-read failing assertion and adjust"),
        ModelCalled(
            trajectory_id=tid,
            seq=11,
            ts=ts(11),
            workload=Workload.CODER,
            model_id_reported="fake-deterministic-1",
            usage=usage,
            latency_ms=850.0,
            cost_usd=0.0012,
        ),
        SkillInvoked(trajectory_id=tid, seq=12, ts=ts(12), skill_id="skill-1", skill_version=1),
        PolicyViolation(trajectory_id=tid, seq=13, ts=ts(13), call_id="c2", rule="shell_or_wrapper", detail="bash"),
        TaskCompleted(
            trajectory_id=tid,
            seq=14,
            ts=ts(14),
            outcome=RunOutcome.FINISHED,
            final_patch_ref=H2,
            summary="Fixed inclusive upper bound.",
        ),
    ]
    return Trajectory(
        trajectory_id=tid,
        task_id="repo00-t00",
        agent_version_hash=H,
        model_config_hashes={Workload.CODER: H},
        purpose=RunPurpose.TRAIN,
        seed=1,
        repository=RepositoryRef(name="repo00", commit="0000001"),
        limits=limits(),
        started_at=ts(0),
        ended_at=ts(15),
        outcome=RunOutcome.FINISHED,
        visible_tests=TestSummary(passed=5),
        final_patch_ref=H2,
        usage=usage,
        cost_usd=0.0012,
        wall_ms=14_000.0,
        sandbox_ms=9_000.0,
        events=tuple(events),
    )


def skill() -> Skill:
    return Skill(
        skill_id="skill-1",
        lineage_id="lin-skill-1",
        version=1,
        name="reproduce_then_fix",
        description="Run the failing visible test first to capture the exact assertion before editing.",
        trigger=SkillTrigger(
            description="A visible test fails with an assertion error",
            categories=(FailureCategory.TEST_INTERPRETATION,),
            families=("bugfix",),
            keywords=("AssertionError",),
        ),
        input_schema={"type": "object", "properties": {"test_path": {"type": "string"}}},
        steps=(
            SkillStep(tool="run_tests", arguments_template={}, description="Run the visible tests first"),
            SkillStep(
                tool="read_file",
                arguments_template={"path": "{test_path}"},
                description="Read the failing test to see the exact assertion",
            ),
        ),
        expected_outcome="The failing assertion is visible before any edit is made.",
        evidence=(ProvenanceRef(source_type=ProvenanceSource.EXPERIENCE, source_id="exp-1"),),
        known_limitations=("Not useful when the failure is an import error",),
    )


def validated_skill() -> Skill:
    return Skill.model_validate(skill().model_dump() | {"validation_status": SkillValidationStatus.VALIDATED})


def skill_trial() -> SkillTrial:
    pairs = (
        TrialPair(task_id="t1", with_trajectory_id="a1", without_trajectory_id="b1", with_passed=True,
                  without_passed=False, invoked=True),
        TrialPair(task_id="t2", with_trajectory_id="a2", without_trajectory_id="b2", with_passed=True,
                  without_passed=True, invoked=False),
    )  # fmt: skip
    return SkillTrial(
        trial_id="trial-1",
        skill_id="skill-1",
        skill_version=1,
        rule=TrialRule(),
        pairs=pairs,
        paired_diff=0.5,
        regressions=0,
        invocations=1,
        decision=SkillValidationStatus.VALIDATED,
        reason="paired difference +0.50 over 2 pairs, no regression",
    )


def memory_items() -> list[Contract]:
    prov = (ProvenanceRef(source_type=ProvenanceSource.TRAJECTORY, source_id="traj-1"),)
    base: dict[str, Any] = {
        "lineage_id": "lin-1",
        "version": 1,
        "confidence": 0.6,
        "provenance": prov,
        "created_by": "consolidator",
        "valid_from": ts(0),
    }
    return [
        EpisodicMemoryItem(
            item_id="mem-1",
            trajectory_id="traj-1",
            task_id="repo00-t00",
            outcome=RunOutcome.FINISHED,
            passed=True,
            summary="Fixed an off-by-one.",
            **base,
        ),
        SemanticKnowledgeItem(
            item_id="mem-2",
            statement="Range helpers in this codebase are inclusive.",
            applicability=Applicability(categories=(FailureCategory.INCORRECT_MODIFICATION,)),
            valid_to=ts(100),
            **base,
        ),
        ProceduralMemoryItem(item_id="mem-3", skill=skill(), **base),
        ImprovementMemoryItem(
            item_id="mem-4",
            episode_id="ep-1",
            strategy=StrategyArm.PLANNING_POLICY,
            summary="Raising max_plan_steps did not help.",
            verified_reward=-0.04,
            **base,
        ),
    ]


def comparison(
    candidate_id: str = "cand-1", stage: EvalStage = EvalStage.SCREEN, **overrides: Any
) -> EvaluationComparison:
    data: dict[str, Any] = {
        "comparison_id": f"cmp-{candidate_id}-{stage.value}",
        "candidate_id": candidate_id,
        "stage": stage,
        "split": Split.SELECTION,
        "parent_run_id": "run-p",
        "child_run_id": "run-c",
        "n_tasks": 20,
        "parent_success": 0.5,
        "child_success": 0.6,
        "paired_diff": 0.1,
        "ci_low": -0.05,
        "ci_high": 0.25,
        "ci_level": 0.9,
        "regression_rate": 0.1,
        "safety_violations": 0,
        "cost_usd": 0.5,
        "decision": Decision.CONTINUE,
        "rule_hash": H,
    }
    data.update(overrides)
    return EvaluationComparison.model_validate(data)


def top_level_examples() -> list[BaseModel]:
    manifest = dummy_manifest()
    spec = SplitSpec(seed=7, heldout_family="refactor")
    ctx = LearningContext(feature_spec="repo-v1", names=("bias", "recurrence"), values=(1.0, 0.25))
    return [
        task_spec(),
        manifest,
        spec,
        assign_splits(manifest, spec),
        coder_model(),
        ChatRequest(
            workload=Workload.CODER,
            model_config_hash=H,
            messages=(ChatMessage(role="system", content="sys"), ChatMessage(role="user", content="fix")),
            tools=(ToolSchema(name="read_file", description="Read a file", parameters={"type": "object"}),),
            seed=1,
        ),
        ChatResponse(
            model_id_reported="fake-deterministic-1",
            message=ChatMessage(role="assistant", content=""),
            tool_calls=(ToolCallRequest(call_id="c1", name="read_file", arguments={"path": "a.py"}),),
            finish_reason="tool_calls",
            usage=Usage(prompt_tokens=10, completion_tokens=5),
            latency_ms=1.0,
            cost_usd=0.0,
        ),
        ToolCall(call_id="c1", tool="read_file", arguments={"path": "a.py"}, rationale="Need the source."),
        ToolResult(call_id="c1", exit_code=0, output_preview="def f(): ...", output_ref=H2, duration_ms=3.0),
        v0_bundle(),
        skill_trial(),
        SkillLibrary(
            snapshot_id="skills-1",
            skills=(skill().model_copy(update={"validation_status": SkillValidationStatus.VALIDATED}),),
        ),
        HarnessPatch(ops=(PatchOp(op="replace", path="/planning/max_plan_steps", value=10),)),
        trajectory(),
        RunResult(trajectory_id="traj-1", outcome=RunOutcome.FINISHED, usage=Usage(), cost_usd=0.0, wall_ms=1.0),
        Experience(
            experience_id="exp-1",
            trajectory_id="traj-1",
            kind=ExperienceKind.FAILURE,
            category=FailureCategory.TEST_INTERPRETATION,
            attribution=Attribution.MODEL,
            evidence=(EvidenceRef(trajectory_id="traj-1", seq=8, note="1 failing test ignored"),),
            root_cause_hypothesis="Agent finished despite a failing visible test.",
            alternatives=("The test may be flaky",),
            confidence=0.55,
            lesson="Do not finish while visible tests fail.",
            analyzer=AnalyzerSource.HYBRID,
        ),
        *memory_items(),
        RetrievalResult(
            retrieval_id="ret-1",
            query=RetrievalQuery(
                text="off-by-one in range parsing",
                memory_types=(MemoryType.EPISODIC, MemoryType.SEMANTIC),
                filters={"family": "bugfix"},
                k=3,
                snapshot_id="snap-1",
            ),
            items=(RetrievedItem(item_id="mem-1", version=1, memory_type=MemoryType.EPISODIC, score=0.82),),
        ),
        MemorySnapshot(snapshot_id="snap-1", item_versions=(("mem-1", 1), ("mem-2", 1)), item_count=2),
        Candidate(
            candidate_id="cand-1",
            choice_id="choice-1",
            parent_version_hash=H,
            strategy=StrategyArm.PLANNING_POLICY,
            patch=HarnessPatch(ops=(PatchOp(op="replace", path="/planning/replan_after_steps", value=10),)),
            modification_description="Force a re-plan after 10 steps without progress.",
            target_failure_category=FailureCategory.PLANNING,
            supporting_experience_ids=("exp-1",),
            expected_benefit="Fewer runs that stall in the act phase.",
            expected_cost_usd=0.8,
            regression_risks=("Extra plan calls cost tokens",),
            risk_level=RiskLevel.LOW,
        ),
        StrategyChoice(
            choice_id="choice-1",
            learning_policy_id="pol-1",
            experiment_id="exp-b4",
            generation=3,
            context=ctx,
            arm=StrategyArm.PLANNING_POLICY,
            arm_scores={StrategyArm.PLANNING_POLICY: 0.12, StrategyArm.WORKFLOW: 0.05},
            arm_propensities={StrategyArm.PLANNING_POLICY: 0.61, StrategyArm.WORKFLOW: 0.39},
            propensity=0.61,
            rng_seed=42,
        ),
        LearningPolicyRecord(
            policy_id="pol-1",
            family="repo-b4",
            version=1,
            selector=SelectorConfig(algorithm=SelectorAlgorithm.LIN_TS),
            feature_spec_hash=H2,
            state_hash=H,
        ),
        initial_state(SelectorConfig(algorithm=SelectorAlgorithm.NON_CONTEXTUAL_TS), seed=1),
        EvaluationRequest(
            request_id="req-1",
            candidate_id="cand-1",
            parent_version_hash=H,
            child_version_hash=H2,
            split=Split.SELECTION,
            stage=EvalStage.SCREEN,
            task_ids=("repo03-t00",),
            seeds=(1,),
            limits=limits(),
        ),
        TaskEvaluation(
            evaluation_id="ev-1",
            benchmark_run_id="br-1",
            task_id="repo03-t00",
            repeat_idx=0,
            trajectory_id="traj-9",
            outcome=RunOutcome.FINISHED,
            attribution=Attribution.MODEL,
            passed=True,
            hidden_tests=TestSummary(passed=6),
            regression_tests=TestSummary(passed=30),
            static_analysis=StaticAnalysis(ruff_violations=0, mypy_errors=None),
            security=SecurityFindings(bandit_ran=True),
        ),
        comparison(),
        Promotion(
            promotion_id="promo-1",
            kind=PromotionKind.PROMOTE,
            experiment_id="exp-b4",
            agent_id="agent-1",
            candidate_id="cand-1",
            from_version_hash="sha256:" + "a" * 64,
            to_version_hash="sha256:" + "b" * 64,
            comparison_ids=("cmp-1", "cmp-2"),
            rule_hash="sha256:" + "c" * 64,
            reason="confirm promote",
        ),
        issue_reward("choice-1", [comparison()], {"cand-1": 0.5}, RewardConfig()),
        example_experiment("B4"),
        example_experiment("B3"),
        MetricsSnapshot(
            experiment_id="exp-b4",
            checkpoint_generation=4,
            cumulative_cost_usd=12.5,
            values=(
                MetricValue(name="P", value=0.42, n=170),
                MetricValue(name="LE", value=None, n=0, reason="learning cost is zero"),
            ),
        ),
        TaskOutcome(task_id="repo03-t00", passed=True),
        FailureObservation(
            failure_id="exp-1", category=FailureCategory.PLANNING, cluster_id="cl-1", targeted_lesson_active=True
        ),
        SkillRetrievalObservation(trajectory_id="traj-1", skill_id="skill-1", invoked=True, run_passed=True),
        StudyPlan(
            name="study-1",
            kind="pilot",
            split_digest=H,
            settings_digest=H,
            runs=(
                PlannedRun(name="b0-s1", arm="B0", seed=1, config_hash=H),
                PlannedRun(name="b4-s1", arm="B4", seed=1, config_hash=H2),
            ),
            primary=(Contrast(contrast_id="B4-B0", treatment="B4", control="B0"),),
        ),
        EnvironmentManifest(
            code_commit="0" * 40,
            code_dirty=False,
            lock_hash=H,
            benchmark_lock_hash=H2,
            agent_image_id="sha256:agent",
            grader_image_id="sha256:grader",
            model_ids={"coder": "gpt-6-luna"},
            pricing_versions=("2026-09",),
            embedder="hashing-v1",
            python="3.13.1",
            platform="linux",
        ),
        CheckpointResult(
            result_id="res-1",
            experiment_id="study-1.b0-s1",
            generation=0,
            agent_version_hash=H,
            learning_usd=0.0,
            test_usd=0.01,
            evaluations=(
                TaskEvaluation(
                    evaluation_id="ev-2",
                    benchmark_run_id="res-1",
                    task_id="repo03-t00",
                    repeat_idx=0,
                    trajectory_id="traj-9",
                    outcome=RunOutcome.FINISHED,
                    attribution=Attribution.MODEL,
                    passed=False,
                    hidden_tests=TestSummary(failed=1),
                    regression_tests=TestSummary(passed=1),
                    static_analysis=StaticAnalysis(ruff_violations=0, mypy_errors=None),
                    security=SecurityFindings(bandit_ran=True),
                ),
            ),
        ),
    ]


def collect_instances(obj: Any) -> Iterator[BaseModel]:
    if isinstance(obj, BaseModel):
        yield obj
        for name in type(obj).model_fields:
            yield from collect_instances(getattr(obj, name))
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            yield from collect_instances(item)
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from collect_instances(value)


def all_examples() -> dict[type[BaseModel], BaseModel]:
    """First example instance per contract type (top-level and nested)."""
    out: dict[type[BaseModel], BaseModel] = {}
    for top in top_level_examples():
        for inst in collect_instances(top):
            out.setdefault(type(inst), inst)
    return out
