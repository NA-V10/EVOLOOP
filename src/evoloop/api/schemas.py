"""Response and request models. Research records are returned as their contracts; these models add the listing fields
and leave out what the API must not return (references to hidden-test output, journal payloads)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, StringConstraints

from evoloop.contracts.candidate import Candidate
from evoloop.contracts.enums import (
    ApprovalState,
    Attribution,
    CandidateStatus,
    Decision,
    EvalStage,
    MemoryStatus,
    MemoryType,
    PromotionKind,
    RiskLevel,
    RunOutcome,
    RunPurpose,
    SkillValidationStatus,
    StrategyArm,
)
from evoloop.contracts.evaluation import EvaluationComparison, RewardComponents
from evoloop.contracts.events import TrajectoryEvent
from evoloop.contracts.experience import Experience
from evoloop.contracts.experiment import ExperimentConfig
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.memory import MemoryItem
from evoloop.contracts.meta import LearningContext, LearningPolicyRecord
from evoloop.contracts.metrics import MetricValue
from evoloop.contracts.model import Usage
from evoloop.contracts.skill import Skill, SkillTrial
from evoloop.contracts.study import EnvironmentManifest, StudyPlan
from evoloop.contracts.task import ExecutionLimits, RepositoryRef, TaskSpec
from evoloop.contracts.tools import TestSummary


class Out(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())


class Page[T](Out):
    items: list[T]
    next_cursor: str | None = None
    """Pass as ``after`` for the next page; null on the last page."""


class Session(Out):
    approvals: bool
    """Whether this server can record approval decisions (it has the operator's database login)."""


# ------------------------------------------------------------------ tasks and benchmarks


class TaskOut(Out):
    spec: TaskSpec
    difficulty: str
    splits: dict[str, str]
    """Split file name to the part this task belongs to: train, trial, selection or test."""


class BenchmarkOut(Out):
    name: str
    version: str
    manifest_hash: str
    pinned: bool
    """Whether the hash covers task statements and hidden tests (needed for a confirmatory study)."""
    tasks: int
    families: dict[str, int]
    repositories: dict[str, int]
    difficulty: dict[str, int]
    splits: dict[str, dict[str, int]]


# ------------------------------------------------------------------ trajectories


class TrajectoryOut(Out):
    trajectory_id: str
    task_id: str
    purpose: RunPurpose
    agent_version_hash: str
    experiment_id: str | None
    seed: int
    repeat_idx: int
    started_at: datetime
    ended_at: datetime | None
    last_event_at: datetime | None
    events: int
    finalized: bool
    outcome: RunOutcome | None
    visible_tests: TestSummary | None
    passed: bool | None
    """The grader's verdict, or null if no grade is stored for this run."""
    usage: Usage
    cost_usd: float
    wall_ms: float
    sandbox_ms: float


class GradeOut(Out):
    """A stored evaluation: counts only. Hidden-test names and output stay in the sealed store."""

    task_id: str
    repeat_idx: int
    trajectory_id: str
    outcome: RunOutcome
    attribution: Attribution
    passed: bool
    hidden_tests: TestSummary
    regression_tests: TestSummary
    security_violation: bool


class TrajectoryDetail(Out):
    header: TrajectoryOut
    repository: RepositoryRef
    limits: ExecutionLimits
    models: dict[str, str]
    """Workload to model id."""
    memory_snapshot_id: str | None
    learning_policy_id: str | None
    final_patch_ref: str | None
    grade: GradeOut | None


class EventPage(Out):
    items: list[TrajectoryEvent]
    next_seq: int | None = None
    """Pass as ``after_seq`` for the next page."""


class ArtifactOut(Out):
    ref: str
    media_type: str
    size: int
    truncated: bool
    text: str


# ------------------------------------------------------------------ experience and memory


class ExperienceOut(Out):
    experience: Experience
    task_id: str
    experiment_id: str | None
    signal: str | None
    created_at: datetime


class ClusterOut(Out):
    cluster_id: str
    category: str
    scope: str | None
    experiences: int
    trajectories: int
    tasks: list[str]


class MemoryOut(Out):
    item: MemoryItem
    text: str
    scope: str | None
    retrievals: int
    """How often this version was returned to an agent."""


class GraphNode(Out):
    id: str
    kind: str
    label: str
    status: str | None = None


class GraphEdge(Out):
    source: str
    target: str
    relation: str


class Graph(Out):
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    truncated: bool = False


class MemorySummary(Out):
    memory_type: MemoryType
    status: MemoryStatus
    scope: str | None
    items: int


class SkillOut(Out):
    skill: Skill
    scope: str | None
    created_at: datetime
    trials: list[SkillTrial]


# ------------------------------------------------------------------ agents and evolution


class ActiveVersion(Out):
    experiment_id: str
    version_hash: str
    updated_at: datetime


class AgentOut(Out):
    agent_id: str
    name: str
    description: str
    experiment_id: str | None
    created_at: datetime
    active: list[ActiveVersion]


class PromotionOut(Out):
    promotion_id: str
    kind: PromotionKind
    experiment_id: str
    agent_id: str
    candidate_id: str | None
    from_version_hash: str | None
    to_version_hash: str
    comparison_ids: list[str]
    reason: str
    actor: str
    created_at: datetime


class Change(Out):
    path: str
    before: Any = None
    after: Any = None


class VersionOut(Out):
    version_hash: str
    origin: str
    generation: int
    created_at: datetime
    git_commit: str | None
    parents: list[str]
    bundle: HarnessBundle
    changes: list[Change]
    """Differences from the first parent."""


class CandidateOut(Out):
    candidate: Candidate
    """With its current status and approval state."""
    experiment_id: str | None
    generation: int | None
    created_by: str
    created_at: datetime
    approval_note: str | None
    comparisons: list[EvaluationComparison]


class CandidateDetail(Out):
    summary: CandidateOut
    changes: list[Change]
    grades: list[CandidateGrades]
    promotions: list[PromotionOut]


class CandidateGrades(Out):
    stage: EvalStage
    role: str
    evaluations: list[GradeOut]


class ApprovalDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approve: bool
    note: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2_000)]
    """Why. Recorded with the decision."""


class LineageNode(Out):
    version_hash: str
    origin: str
    generation: int
    created_at: datetime
    active_in: list[str]
    candidate_id: str | None
    candidate_status: CandidateStatus | None
    strategy: StrategyArm | None
    description: str | None
    risk_level: RiskLevel | None
    selection_gain: float | None
    """Paired difference in success against its parent at the last evaluated stage."""
    results: list[VersionResult]


class VersionResult(Out):
    """Held-out success of a version at one checkpoint."""

    experiment_id: str
    generation: int
    success: MetricValue


class LineageEdge(Out):
    parent: str
    child: str
    relation: str


class Lineage(Out):
    nodes: list[LineageNode]
    edges: list[LineageEdge]
    archived: list[CandidateOut]
    """Candidates without a version: patches that were refused."""


# ------------------------------------------------------------------ experiments


class ExperimentOut(Out):
    experiment_id: str
    recorded: bool
    """False for runs made before the experiment manager existed: only their trajectories are stored."""
    name: str
    arm: str | None
    seed: int | None
    study: str | None
    study_kind: str | None
    plan_hash: str | None
    created_at: datetime
    completed: bool
    generation: int | None
    """Latest generation in the journal."""
    generations: int | None
    last_step: str | None
    last_step_at: datetime | None
    withheld: bool
    """Test results are withheld until every planned run of the study is complete."""
    learning_usd: float | None
    runs: int
    runs_usd: float


class StepOut(Out):
    seq: int
    key: str
    at: datetime


class ExperimentDetail(Out):
    summary: ExperimentOut
    config: ExperimentConfig | None
    environment: EnvironmentManifest | None
    steps: list[StepOut]
    promotions: list[PromotionOut]
    waiting_for_approval: list[str]


class CheckpointOut(Out):
    generation: int
    agent_version_hash: str
    success: MetricValue
    learning_usd: float
    test_usd: float
    reused_from: int | None
    ungraded: int
    mean_run_usd: float | None
    mean_run_ms: float | None
    evaluations: list[GradeOut]


class ExperimentResults(Out):
    experiment_id: str
    withheld: str | None
    """Why results are not shown, or null."""
    checkpoints: list[CheckpointOut]
    learning_efficiency: list[MetricValue]
    comparisons: list[EvaluationComparison]


class StudyOut(Out):
    plan_hash: str
    plan: StudyPlan | None
    name: str
    kind: str
    experiments: list[str]
    completed: int
    planned: int
    report: bool


class StudyReport(Out):
    plan_hash: str
    file: str
    report: dict[str, Any]
    """The ``study-report/1`` document written by ``evoloop experiment report``."""


class ExperimentMetrics(Out):
    experiment: ExperimentOut
    success: MetricValue | None
    initial_success: MetricValue | None
    learning_efficiency: MetricValue | None
    """Over the whole run: gain in held-out success per US dollar of learning."""
    candidates: dict[CandidateStatus, int]
    regression_rate: MetricValue | None
    """Mean regression rate of the candidates that were promoted."""
    acceptance_rate: MetricValue


class Totals(Out):
    trajectories: dict[RunPurpose, int]
    runs_usd: float
    experiences: dict[str, int]
    memory_items: dict[MemoryType, int]
    skills: dict[SkillValidationStatus, int]
    candidates: dict[CandidateStatus, int]
    pending_approvals: int


class MetricsOut(Out):
    totals: Totals
    experiments: list[ExperimentMetrics]


# ------------------------------------------------------------------ learning policies


class PolicyFamily(Out):
    family: str
    """The experiment the policy belongs to."""
    algorithm: str
    versions: int
    rewards: int
    latest: LearningPolicyRecord


class PolicyVersion(Out):
    record: LearningPolicyRecord
    actor: str
    created_at: datetime


class EpisodeCandidate(Out):
    candidate_id: str
    status: CandidateStatus
    approval_state: ApprovalState
    description: str
    generation_cost_usd: float | None
    decisions: list[Decision]


class Episode(Out):
    choice_id: str
    generation: int
    arm: StrategyArm
    propensity: float
    arm_scores: dict[StrategyArm, float]
    arm_propensities: dict[StrategyArm, float]
    context: LearningContext
    policy_version: int
    candidates: list[EpisodeCandidate]
    reward: float | None
    reward_components: RewardComponents | None
    cost_usd: float | None
    created_at: datetime


class PolicyDetail(Out):
    family: str
    versions: list[PolicyVersion]
    episodes: list[Episode]


# ------------------------------------------------------------------ live


class LiveRun(Out):
    trajectory_id: str
    task_id: str
    purpose: RunPurpose
    experiment_id: str | None
    started_at: datetime
    last_event_at: datetime | None
    events: int


class LiveState(Out):
    running: list[LiveRun]
    """Unfinished runs. One without recent events was probably interrupted."""
    withheld_running: int
    """Unfinished test runs of incomplete studies: counted, not shown."""
    experiments: list[LiveExperiment]
    pending_approvals: int


class LiveExperiment(Out):
    experiment_id: str
    generation: int | None
    last_step: str
    last_step_at: datetime
