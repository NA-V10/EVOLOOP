"""Closed vocabularies used across contracts. Changing a member is a schema change."""

from __future__ import annotations

from enum import StrEnum


class Split(StrEnum):
    TRAIN = "train"
    SELECTION = "selection"
    TEST = "test"


class Slice(StrEnum):
    DEFAULT = "default"
    FAMILY_HELDOUT = "family_heldout"


class Workload(StrEnum):
    CODER = "coder"
    ANALYZER = "analyzer"
    SKILL_EXTRACTOR = "skill_extractor"
    IMPROVER = "improver"
    META_WORKER = "meta_worker"


class RunPurpose(StrEnum):
    TRAIN = "train"
    SKILL_TRIAL = "skill_trial"
    SELECTION_EVAL = "selection_eval"
    TEST_EVAL = "test_eval"
    PILOT = "pilot"
    """Runtime smoke tests and budget pilots (``evoloop run-task``). Never consumed by learning or evaluation."""


class RunOutcome(StrEnum):
    """How a run *terminated*. Pass/fail is decided only by the grader (TaskEvaluation.passed)."""

    FINISHED = "finished"
    """The agent called ``finish``."""
    AGENT_ERROR = "agent_error"
    """Unrecoverable agent-side failure, e.g. repeated malformed tool calls."""
    ENV_ERROR = "env_error"
    BUDGET_EXCEEDED = "budget_exceeded"
    SAFETY_STOP = "safety_stop"


class Attribution(StrEnum):
    """Who/what a failure is attributed to. Only MODEL failures count as agent failures."""

    MODEL = "model"
    ENVIRONMENT = "environment"
    AMBIGUOUS_TASK = "ambiguous_task"


class ExperienceKind(StrEnum):
    FAILURE = "failure"
    SUCCESS = "success"
    INEFFICIENCY = "inefficiency"


class FailureCategory(StrEnum):
    PLANNING = "planning"
    REPO_UNDERSTANDING = "repo_understanding"
    CONTEXT_RETRIEVAL = "context_retrieval"
    TOOL_SELECTION = "tool_selection"
    INCORRECT_MODIFICATION = "incorrect_modification"
    TEST_INTERPRETATION = "test_interpretation"
    RECOVERY = "recovery"
    INEFFICIENT_WORKFLOW = "inefficient_workflow"
    OTHER = "other"


class HypothesisStatus(StrEnum):
    """An LLM-generated diagnosis is never 'verified'; evaluation can only support or refute it."""

    HYPOTHESIS = "hypothesis"
    SUPPORTED = "supported"
    REFUTED = "refuted"


class AnalyzerSource(StrEnum):
    DETERMINISTIC = "deterministic"
    LLM = "llm"
    HYBRID = "hybrid"


class MemoryStatus(StrEnum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    EXPIRED = "expired"
    DEPRECATED = "deprecated"


class MemoryType(StrEnum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"
    IMPROVEMENT = "improvement"


class ProvenanceSource(StrEnum):
    TRAJECTORY = "trajectory"
    EXPERIENCE = "experience"
    CLUSTER = "cluster"
    KNOWLEDGE = "knowledge"
    SKILL = "skill"
    CANDIDATE = "candidate"
    IMPROVEMENT_EPISODE = "improvement_episode"


class ProvenanceRelation(StrEnum):
    DERIVED_FROM = "derived_from"
    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"


class SkillValidationStatus(StrEnum):
    PROPOSED = "proposed"
    IN_TRIAL = "in_trial"
    VALIDATED = "validated"
    REJECTED = "rejected"
    DEPRECATED = "deprecated"
    ROLLED_BACK = "rolled_back"


class StrategyArm(StrEnum):
    """REPO improvement strategies (methodology section 6.1)."""

    EPISODIC_RETRIEVAL = "episodic_retrieval"
    SEMANTIC_CONSOLIDATION = "semantic_consolidation"
    SKILL_EXTRACTION = "skill_extraction"
    PLANNING_POLICY = "planning_policy"
    TOOL_POLICY = "tool_policy"
    WORKFLOW = "workflow"
    RETRIEVAL_POLICY = "retrieval_policy"


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

    @property
    def rank(self) -> int:
        return {"low": 0, "medium": 1, "high": 2}[self.value]


class ApprovalState(StrEnum):
    NOT_REQUIRED = "not_required"
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"


class CandidateStatus(StrEnum):
    PROPOSED = "proposed"
    AWAITING_APPROVAL = "awaiting_approval"
    SCREENING = "screening"
    CONFIRMING = "confirming"
    PROMOTED = "promoted"
    REJECTED = "rejected"
    INVALID = "invalid"


class EvalStage(StrEnum):
    SCREEN = "screen"
    CONFIRM = "confirm"


class Decision(StrEnum):
    PROMOTE = "promote"
    REJECT = "reject"
    CONTINUE = "continue"
    """Screen passed; proceed to confirm stage."""


class PromotionKind(StrEnum):
    """A promotion-gate record (ADR-025). All but ``reject`` move an active pointer."""

    PROMOTE = "promote"
    REJECT = "reject"
    ROLLBACK = "rollback"
    INITIALIZE = "initialize"
    """The first pointer of an (experiment, agent): the initial version, before any candidate."""
    SKILLS = "skills"
    """The same harness with a new snapshot of validated skills; the evidence is their skill trials (ADR-027)."""


class Baseline(StrEnum):
    B0 = "B0"
    B1 = "B1"
    B2 = "B2"
    B3 = "B3"
    B4 = "B4"
    ABLATION = "ablation"


class SelectorAlgorithm(StrEnum):
    UNIFORM = "uniform"
    LIN_TS = "lin_ts"
    LIN_UCB = "lin_ucb"
    NON_CONTEXTUAL_TS = "non_contextual_ts"
    FIXED_ARM = "fixed_arm"


class PolicyChangeKind(StrEnum):
    """How a learning-policy version came to be (ADR-026)."""

    INITIAL = "initial"
    UPDATE = "update"
    ROLLBACK = "rollback"


class RewardAggregate(StrEnum):
    MAX = "max"
    MEAN = "mean"
