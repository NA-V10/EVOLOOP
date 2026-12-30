"""Sealed-schema tables: ``selection_eval``/``test_eval`` trajectories and the evaluation records (M6, ADR-025),
and the experiment manager's records (M8, ADR-027).

Kept in its own module so the learning plane and the trajectory collector cannot import it (import-linter). The
database enforces the same separation: the learner role has no privileges on schema ``sealed`` at all.
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID

from evoloop.contracts.enums import Attribution, Decision, EvalStage, Split
from evoloop.db.tables import SEALED_PURPOSES, _created, _in, metadata, trajectory_tables

sealed_trajectories = trajectory_tables(metadata, "sealed", SEALED_PURPOSES)

EVAL_STAGES = tuple(EvalStage)
DECISIONS = tuple(Decision)
EVAL_SPLITS = (Split.SELECTION, Split.TEST)
RUN_ROLES = ("parent", "child")
ATTRIBUTIONS = tuple(Attribution)

promotion_rules = sa.Table(
    "promotion_rules",
    metadata,
    sa.Column("experiment_id", sa.Text, primary_key=True),
    sa.Column("rule_hash", sa.Text, nullable=False),
    sa.Column("payload", JSONB, nullable=False, comment="PromotionRule, frozen for the experiment"),
    _created(),
    schema="sealed",
    comment="immutable",
)

benchmark_runs = sa.Table(
    "benchmark_runs",
    metadata,
    sa.Column("id", UUID(as_uuid=False), primary_key=True),
    sa.Column("experiment_id", sa.Text, sa.ForeignKey("sealed.promotion_rules.experiment_id"), nullable=False),
    sa.Column("candidate_id", UUID(as_uuid=False), sa.ForeignKey("core.candidates.id"), nullable=True),
    sa.Column("role", sa.Text, nullable=False),
    sa.Column("agent_version_hash", sa.Text, sa.ForeignKey("core.agent_versions.content_hash"), nullable=False),
    sa.Column("split", sa.Text, nullable=False),
    sa.Column("stage", sa.Text, nullable=False),
    sa.Column("task_ids", ARRAY(sa.Text), nullable=False),
    sa.Column("seeds", ARRAY(sa.BigInteger), nullable=False),
    sa.Column("repeats", sa.Integer, nullable=False),
    sa.Column("rule_hash", sa.Text, nullable=False),
    sa.Column("benchmark_lock_hash", sa.Text, nullable=False, comment="sha256 of the sealed lock checked first"),
    _created(),
    sa.CheckConstraint(_in("role", RUN_ROLES), name="ck_benchmark_runs_role"),
    sa.CheckConstraint(_in("split", EVAL_SPLITS), name="ck_benchmark_runs_split"),
    sa.CheckConstraint(_in("stage", EVAL_STAGES), name="ck_benchmark_runs_stage"),
    sa.CheckConstraint(
        "repeats > 0 AND cardinality(task_ids) > 0 AND cardinality(seeds) > 0", name="ck_benchmark_runs_shape"
    ),
    sa.Index("ix_benchmark_runs_candidate", "candidate_id"),
    schema="sealed",
    comment="immutable",
)

task_evaluations = sa.Table(
    "task_evaluations",
    metadata,
    sa.Column("id", UUID(as_uuid=False), primary_key=True, comment="TaskEvaluation.evaluation_id"),
    sa.Column("benchmark_run_id", UUID(as_uuid=False), sa.ForeignKey("sealed.benchmark_runs.id"), nullable=False),
    sa.Column("task_id", sa.Text, nullable=False),
    sa.Column("repeat_idx", sa.Integer, nullable=False),
    sa.Column("trajectory_id", UUID(as_uuid=False), sa.ForeignKey("sealed.trajectories.id"), nullable=False),
    sa.Column("passed", sa.Boolean, nullable=False),
    sa.Column("attribution", sa.Text, nullable=False),
    sa.Column("security_violation", sa.Boolean, nullable=False),
    sa.Column("payload", JSONB, nullable=False, comment="TaskEvaluation"),
    _created(),
    sa.CheckConstraint(_in("attribution", ATTRIBUTIONS), name="ck_task_evaluations_attribution"),
    sa.CheckConstraint("attribution <> 'environment' OR NOT passed", name="ck_task_evaluations_fault"),
    sa.UniqueConstraint("benchmark_run_id", "task_id", "repeat_idx", name="uq_task_evaluations_pair"),
    sa.UniqueConstraint("trajectory_id", name="uq_task_evaluations_trajectory"),
    schema="sealed",
    comment="immutable",
)

evaluation_comparisons = sa.Table(
    "evaluation_comparisons",
    metadata,
    sa.Column("id", UUID(as_uuid=False), primary_key=True, comment="EvaluationComparison.comparison_id"),
    sa.Column("candidate_id", UUID(as_uuid=False), sa.ForeignKey("core.candidates.id"), nullable=False),
    sa.Column("stage", sa.Text, nullable=False),
    sa.Column("parent_run_id", UUID(as_uuid=False), sa.ForeignKey("sealed.benchmark_runs.id"), nullable=False),
    sa.Column("child_run_id", UUID(as_uuid=False), sa.ForeignKey("sealed.benchmark_runs.id"), nullable=False),
    sa.Column("n_tasks", sa.Integer, nullable=False),
    sa.Column("parent_success", sa.Float, nullable=False),
    sa.Column("child_success", sa.Float, nullable=False),
    sa.Column("paired_diff", sa.Float, nullable=False),
    sa.Column("ci_low", sa.Float, nullable=False),
    sa.Column("ci_high", sa.Float, nullable=False),
    sa.Column("ci_level", sa.Float, nullable=False),
    sa.Column("regression_rate", sa.Float, nullable=False),
    sa.Column("safety_violations", sa.Integer, nullable=False),
    sa.Column("cost_usd", sa.Float, nullable=False),
    sa.Column("decision", sa.Text, nullable=False),
    sa.Column("rule_hash", sa.Text, nullable=False),
    sa.Column("payload", JSONB, nullable=False, comment="EvaluationComparison"),
    _created(),
    sa.CheckConstraint(_in("stage", EVAL_STAGES), name="ck_evaluation_comparisons_stage"),
    sa.CheckConstraint(_in("decision", DECISIONS), name="ck_evaluation_comparisons_decision"),
    sa.CheckConstraint(
        "(stage = 'screen' AND decision IN ('continue', 'reject'))"
        " OR (stage = 'confirm' AND decision IN ('promote', 'reject'))",
        name="ck_evaluation_comparisons_stage_decision",
    ),
    sa.CheckConstraint("ci_low <= paired_diff AND paired_diff <= ci_high", name="ck_evaluation_comparisons_ci"),
    sa.UniqueConstraint("candidate_id", "stage", name="uq_evaluation_comparisons_stage"),
    schema="sealed",
    comment="immutable",
)

# ------------------------------------------------------------------ experiment manager (M8)

experiments = sa.Table(
    "experiments",
    metadata,
    sa.Column("id", sa.Text, primary_key=True),
    sa.Column("name", sa.Text, nullable=False),
    sa.Column("arm", sa.Text, nullable=False),
    sa.Column("seed", sa.BigInteger, nullable=False),
    sa.Column("config_hash", sa.Text, nullable=False),
    sa.Column("config", JSONB, nullable=False, comment="ExperimentConfig"),
    sa.Column("plan_hash", sa.Text, nullable=False),
    sa.Column("plan", JSONB, nullable=False, comment="StudyPlan: the pre-registration the run belongs to"),
    sa.Column("environment", JSONB, nullable=False, comment="EnvironmentManifest at the start"),
    _created(),
    sa.Index("ix_experiments_plan", "plan_hash"),
    schema="sealed",
    comment="immutable; written before the first run (ADR-027)",
)

experiment_steps = sa.Table(
    "experiment_steps",
    metadata,
    sa.Column("experiment_id", sa.Text, sa.ForeignKey("sealed.experiments.id"), primary_key=True),
    sa.Column("key", sa.Text, primary_key=True),
    sa.Column("seq", sa.Integer, nullable=False),
    sa.Column("payload", JSONB, nullable=False, comment="what the step returned"),
    _created(),
    sa.UniqueConstraint("experiment_id", "seq", name="uq_experiment_steps_seq"),
    schema="sealed",
    comment="immutable journal: a finished step is never repeated when an experiment resumes",
)

experiment_results = sa.Table(
    "experiment_results",
    metadata,
    sa.Column("id", UUID(as_uuid=False), primary_key=True, comment="CheckpointResult.result_id"),
    sa.Column("experiment_id", sa.Text, sa.ForeignKey("sealed.experiments.id"), nullable=False),
    sa.Column("generation", sa.Integer, nullable=False),
    sa.Column("agent_version_hash", sa.Text, sa.ForeignKey("core.agent_versions.content_hash"), nullable=False),
    sa.Column("reused_from", sa.Integer, nullable=True, comment="earlier generation whose runs these are"),
    sa.Column("payload", JSONB, nullable=False, comment="CheckpointResult"),
    _created(),
    sa.UniqueConstraint("experiment_id", "generation", name="uq_experiment_results_generation"),
    schema="sealed",
    comment="immutable; the test split at each pre-registered checkpoint",
)
