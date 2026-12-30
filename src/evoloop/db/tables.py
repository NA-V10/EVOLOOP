"""SQLAlchemy Core table definitions for the M2 schema (data-model.md section 2).

This module describes the schema at the *current* migration head; the migrations themselves are frozen snapshots and
never import it. ``tests/integration/test_db_migrations.py`` checks that the migrated database matches these tables.

Contracts are Pydantic models; the tables hold their validated JSON dumps plus the columns that queries filter on.
Sealed trajectories (``selection_eval``/``test_eval``) have the same shape as core ones but live in the ``sealed``
schema, which the learner role cannot read; their tables are built by :func:`trajectory_tables` and exposed from
``evoloop.db.sealed_tables`` so that learning-plane code cannot even import them (import-linter).
"""

from __future__ import annotations

from dataclasses import dataclass

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID

from evoloop.contracts.enums import (
    AnalyzerSource,
    ApprovalState,
    Attribution,
    CandidateStatus,
    ExperienceKind,
    FailureCategory,
    HypothesisStatus,
    MemoryStatus,
    MemoryType,
    PolicyChangeKind,
    PromotionKind,
    ProvenanceRelation,
    ProvenanceSource,
    RiskLevel,
    RunOutcome,
    RunPurpose,
    SelectorAlgorithm,
    SkillValidationStatus,
    StrategyArm,
    Workload,
)

metadata = sa.MetaData()

SHA256 = r"^sha256:[0-9a-f]{64}$"
CORE_PURPOSES = (RunPurpose.TRAIN, RunPurpose.SKILL_TRIAL, RunPurpose.PILOT)
SEALED_PURPOSES = (RunPurpose.SELECTION_EVAL, RunPurpose.TEST_EVAL)
VERSION_ORIGINS = ("seed", "evolution", "manual", "rollback", "overlay")
"""``overlay``: a baseline's learning-mode view of v0 (ADR-023), never an evolved candidate."""
LINEAGE_RELATIONS = ("mutation", "manual", "rollback", "overlay")


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(str(v)) for v in values)})"


def _created() -> sa.Column[object]:
    return sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now())


# ------------------------------------------------------------------ registry (core)

model_configs = sa.Table(
    "model_configs",
    metadata,
    sa.Column("id", UUID(as_uuid=False), primary_key=True),
    sa.Column("content_hash", sa.Text, nullable=False, unique=True),
    sa.Column("workload", sa.Text, nullable=False),
    sa.Column("provider", sa.Text, nullable=False),
    sa.Column("model_id", sa.Text, nullable=False),
    sa.Column("params", JSONB, nullable=False, comment="ModelConfig (full validated dump)"),
    sa.Column("pricing_version", sa.Text, nullable=False),
    _created(),
    sa.CheckConstraint(f"content_hash ~ '{SHA256}'", name="ck_model_configs_hash"),
    sa.CheckConstraint(_in("workload", tuple(Workload)), name="ck_model_configs_workload"),
    schema="core",
    comment="immutable",
)

agents = sa.Table(
    "agents",
    metadata,
    sa.Column("id", UUID(as_uuid=False), primary_key=True),
    sa.Column("name", sa.Text, nullable=False, unique=True),
    sa.Column("description", sa.Text, nullable=False, server_default=""),
    sa.Column("experiment_id", sa.Text, nullable=True),
    _created(),
    schema="core",
)

agent_versions = sa.Table(
    "agent_versions",
    metadata,
    sa.Column("id", UUID(as_uuid=False), primary_key=True),
    sa.Column("content_hash", sa.Text, nullable=False, unique=True),
    sa.Column("harness_schema_version", sa.Text, nullable=False),
    sa.Column("harness_bundle", JSONB, nullable=False, comment="HarnessBundle"),
    sa.Column("git_commit", sa.Text, nullable=True),
    sa.Column("skill_snapshot_id", sa.Text, nullable=True),
    sa.Column("origin", sa.Text, nullable=False),
    sa.Column("generation", sa.Integer, nullable=False, server_default="0"),
    _created(),
    sa.CheckConstraint(f"content_hash ~ '{SHA256}'", name="ck_agent_versions_hash"),
    sa.CheckConstraint(_in("origin", VERSION_ORIGINS), name="ck_agent_versions_origin"),
    sa.CheckConstraint("generation >= 0", name="ck_agent_versions_generation"),
    schema="core",
    comment="immutable",
)

agent_lineage = sa.Table(
    "agent_lineage",
    metadata,
    sa.Column("parent_version_id", UUID(as_uuid=False), sa.ForeignKey("core.agent_versions.id"), primary_key=True),
    sa.Column("child_version_id", UUID(as_uuid=False), sa.ForeignKey("core.agent_versions.id"), primary_key=True),
    sa.Column(
        "candidate_id",
        UUID(as_uuid=False),
        sa.ForeignKey("core.candidates.id", name="fk_agent_lineage_candidate"),
        nullable=True,
    ),
    sa.Column("relation", sa.Text, nullable=False),
    _created(),
    sa.CheckConstraint("parent_version_id <> child_version_id", name="ck_agent_lineage_distinct"),
    sa.CheckConstraint(_in("relation", LINEAGE_RELATIONS), name="ck_agent_lineage_relation"),
    schema="core",
    comment="immutable",
)

active_pointers = sa.Table(
    "active_pointers",
    metadata,
    sa.Column("experiment_id", sa.Text, primary_key=True),
    sa.Column("agent_id", UUID(as_uuid=False), sa.ForeignKey("core.agents.id"), primary_key=True),
    sa.Column("version_id", UUID(as_uuid=False), sa.ForeignKey("core.agent_versions.id"), nullable=False),
    sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    schema="core",
    comment="mutable; every change is mirrored to audit.audit_log by trigger",
)

# ------------------------------------------------------------------ audit

audit_log = sa.Table(
    "audit_log",
    metadata,
    sa.Column("id", sa.BigInteger, sa.Identity(always=True), primary_key=True),
    sa.Column("ts", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    sa.Column("actor", sa.Text, nullable=False, server_default=sa.text("current_user")),
    sa.Column("action", sa.Text, nullable=False),
    sa.Column("entity_type", sa.Text, nullable=False),
    sa.Column("entity_id", sa.Text, nullable=False),
    sa.Column("details", JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
    schema="audit",
    comment="immutable; insert-only for the learner and eval roles",
)


# ------------------------------------------------------------------ trajectories (core and sealed)


@dataclass(frozen=True)
class TrajectoryTables:
    """The four tables that hold trajectories in one schema (``core`` or ``sealed``)."""

    schema: str
    purposes: tuple[RunPurpose, ...]
    artifacts: sa.Table
    trajectories: sa.Table
    model_configs: sa.Table
    events: sa.Table


def trajectory_tables(md: sa.MetaData, schema: str, purposes: tuple[RunPurpose, ...]) -> TrajectoryTables:
    artifacts = sa.Table(
        "artifacts",
        md,
        sa.Column("sha256", sa.Text, primary_key=True),
        sa.Column("size", sa.BigInteger, nullable=False),
        sa.Column("media_type", sa.Text, nullable=False),
        sa.Column("storage_uri", sa.Text, nullable=False, comment="relative to the schema's artifact root"),
        _created(),
        sa.CheckConstraint(f"sha256 ~ '{SHA256}'", name=f"ck_{schema}_artifacts_ref"),
        sa.CheckConstraint("size >= 0", name=f"ck_{schema}_artifacts_size"),
        schema=schema,
        comment="immutable",
    )
    trajectories = sa.Table(
        "trajectories",
        md,
        sa.Column("id", UUID(as_uuid=False), primary_key=True),
        sa.Column("schema_version", sa.Text, nullable=False),
        sa.Column("task_id", sa.Text, nullable=False),
        sa.Column("agent_version_hash", sa.Text, sa.ForeignKey("core.agent_versions.content_hash"), nullable=False),
        sa.Column("learning_policy_id", sa.Text, nullable=True),
        sa.Column("memory_snapshot_id", sa.Text, nullable=True),
        sa.Column("experiment_id", sa.Text, nullable=True),
        sa.Column("purpose", sa.Text, nullable=False),
        sa.Column("seed", sa.BigInteger, nullable=False),
        sa.Column("repeat_idx", sa.Integer, nullable=False),
        sa.Column("repository", JSONB, nullable=False, comment="RepositoryRef"),
        sa.Column("limits", JSONB, nullable=False, comment="ExecutionLimits"),
        sa.Column("sandbox_image_id", sa.Text, nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("outcome", sa.Text, nullable=True),
        sa.Column("visible_passed", sa.Integer, nullable=True),
        sa.Column("visible_failed", sa.Integer, nullable=True),
        sa.Column("visible_errors", sa.Integer, nullable=True),
        sa.Column("visible_skipped", sa.Integer, nullable=True),
        sa.Column("final_patch_ref", sa.Text, sa.ForeignKey(f"{schema}.artifacts.sha256"), nullable=True),
        sa.Column("recording_ref", sa.Text, sa.ForeignKey(f"{schema}.artifacts.sha256"), nullable=True),
        sa.Column("tokens_prompt", sa.BigInteger, nullable=False, server_default="0"),
        sa.Column("tokens_completion", sa.BigInteger, nullable=False, server_default="0"),
        sa.Column("tokens_cached", sa.BigInteger, nullable=False, server_default="0"),
        sa.Column("tokens_reasoning", sa.BigInteger, nullable=False, server_default="0"),
        sa.Column("cost_usd", sa.Float, nullable=False, server_default="0"),
        sa.Column("wall_ms", sa.Float, nullable=False, server_default="0"),
        sa.Column("sandbox_ms", sa.Float, nullable=False, server_default="0"),
        sa.Column("finalized", sa.Boolean, nullable=False, server_default=sa.false()),
        _created(),
        sa.CheckConstraint(_in("purpose", purposes), name=f"ck_{schema}_trajectories_purpose"),
        sa.CheckConstraint(
            "outcome IS NULL OR " + _in("outcome", tuple(RunOutcome)), name=f"ck_{schema}_trajectories_outcome"
        ),
        sa.CheckConstraint("(ended_at IS NULL) = (outcome IS NULL)", name=f"ck_{schema}_trajectories_end"),
        sa.CheckConstraint("NOT finalized OR outcome IS NOT NULL", name=f"ck_{schema}_trajectories_final"),
        sa.CheckConstraint(
            "tokens_prompt >= 0 AND tokens_completion >= 0 AND tokens_cached >= 0 AND tokens_reasoning >= 0"
            " AND cost_usd >= 0 AND wall_ms >= 0 AND sandbox_ms >= 0 AND repeat_idx >= 0",
            name=f"ck_{schema}_trajectories_nonneg",
        ),
        sa.Index(f"ix_{schema}_trajectories_task", "task_id"),
        sa.Index(f"ix_{schema}_trajectories_experiment", "experiment_id"),
        sa.Index(f"ix_{schema}_trajectories_purpose", "purpose"),
        schema=schema,
        comment="rows are immutable once finalized",
    )
    model_cfgs = sa.Table(
        "trajectory_model_configs",
        md,
        sa.Column("trajectory_id", UUID(as_uuid=False), sa.ForeignKey(f"{schema}.trajectories.id"), primary_key=True),
        sa.Column("workload", sa.Text, primary_key=True),
        sa.Column("model_config_hash", sa.Text, sa.ForeignKey("core.model_configs.content_hash"), nullable=False),
        sa.CheckConstraint(_in("workload", tuple(Workload)), name=f"ck_{schema}_tmc_workload"),
        schema=schema,
        comment="immutable",
    )
    events = sa.Table(
        "trajectory_events",
        md,
        sa.Column("trajectory_id", UUID(as_uuid=False), sa.ForeignKey(f"{schema}.trajectories.id"), primary_key=True),
        sa.Column("seq", sa.Integer, primary_key=True),
        sa.Column("type", sa.Text, nullable=False),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("summary", sa.Text, nullable=False, server_default=""),
        sa.Column("payload", JSONB, nullable=False, comment="TrajectoryEvent"),
        sa.Column("artifact_refs", ARRAY(sa.Text), nullable=False, server_default=sa.text("'{}'::text[]")),
        sa.CheckConstraint("seq >= 0", name=f"ck_{schema}_events_seq"),
        sa.Index(f"ix_{schema}_events_type", "type"),
        schema=schema,
        comment="immutable",
    )
    return TrajectoryTables(schema, purposes, artifacts, trajectories, model_cfgs, events)


core_trajectories = trajectory_tables(metadata, "core", CORE_PURPOSES)


# ------------------------------------------------------------------ experience and memory (core, M3)

LEARNING_PURPOSES = (RunPurpose.TRAIN, RunPurpose.SKILL_TRIAL)
"""Trajectories the learning plane may learn from. Pilot runs never are (ADR-017); sealed runs cannot be reached."""
EXPERIENCE_KINDS = tuple(ExperienceKind)
ATTRIBUTIONS = tuple(Attribution)
CATEGORIES = tuple(FailureCategory)
HYPOTHESIS_STATUSES = tuple(HypothesisStatus)
ANALYZERS = tuple(AnalyzerSource)
MEMORY_TYPES = tuple(MemoryType)
MEMORY_STATUSES = tuple(MemoryStatus)
PROVENANCE_SOURCES = tuple(ProvenanceSource)
PROVENANCE_RELATIONS = tuple(ProvenanceRelation)

experiences = sa.Table(
    "experiences",
    metadata,
    sa.Column("id", UUID(as_uuid=False), primary_key=True),
    sa.Column("trajectory_id", UUID(as_uuid=False), sa.ForeignKey("core.trajectories.id"), nullable=False),
    sa.Column("kind", sa.Text, nullable=False),
    sa.Column("category", sa.Text, nullable=True),
    sa.Column("attribution", sa.Text, nullable=False),
    sa.Column("signal", sa.Text, nullable=True, comment="deterministic extractor id; NULL for the LLM classifier"),
    sa.Column("analyzer", sa.Text, nullable=False),
    sa.Column("analyzer_model_config_hash", sa.Text, sa.ForeignKey("core.model_configs.content_hash"), nullable=True),
    sa.Column("confidence", sa.Float, nullable=False),
    sa.Column("status", sa.Text, nullable=False, server_default="hypothesis"),
    sa.Column("payload", JSONB, nullable=False, comment="Experience"),
    _created(),
    sa.CheckConstraint(_in("kind", EXPERIENCE_KINDS), name="ck_experiences_kind"),
    sa.CheckConstraint("category IS NULL OR " + _in("category", CATEGORIES), name="ck_experiences_category"),
    sa.CheckConstraint(_in("attribution", ATTRIBUTIONS), name="ck_experiences_attribution"),
    sa.CheckConstraint(_in("analyzer", ANALYZERS), name="ck_experiences_analyzer"),
    sa.CheckConstraint(_in("status", HYPOTHESIS_STATUSES), name="ck_experiences_status"),
    sa.CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_experiences_confidence"),
    sa.Index("ix_experiences_trajectory", "trajectory_id"),
    sa.Index("ix_experiences_category", "category"),
    schema="core",
    comment="immutable except status, which only the eval role may change",
)

experience_clusters = sa.Table(
    "experience_clusters",
    metadata,
    sa.Column("id", UUID(as_uuid=False), primary_key=True),
    sa.Column("category", sa.Text, nullable=False),
    sa.Column("embedder", sa.Text, nullable=False),
    sa.Column("centroid", ARRAY(sa.Float), nullable=False, comment="embedding of the founding experience"),
    _created(),
    sa.Column("scope", sa.Text, nullable=True, comment="experiment id: clusters never mix experiments (M4)"),
    sa.CheckConstraint(_in("category", CATEGORIES), name="ck_experience_clusters_category"),
    schema="core",
    comment="immutable",
)

cluster_members = sa.Table(
    "cluster_members",
    metadata,
    sa.Column("experience_id", UUID(as_uuid=False), sa.ForeignKey("core.experiences.id"), primary_key=True),
    sa.Column("cluster_id", UUID(as_uuid=False), sa.ForeignKey("core.experience_clusters.id"), nullable=False),
    sa.Column("similarity", sa.Float, nullable=False),
    _created(),
    sa.Index("ix_cluster_members_cluster", "cluster_id"),
    schema="core",
    comment="immutable; an experience joins at most one cluster",
)

memory_items = sa.Table(
    "memory_items",
    metadata,
    sa.Column("id", UUID(as_uuid=False), primary_key=True, comment="one row per item version"),
    sa.Column("lineage_id", UUID(as_uuid=False), nullable=False),
    sa.Column("version", sa.Integer, nullable=False),
    sa.Column("memory_type", sa.Text, nullable=False),
    sa.Column("status", sa.Text, nullable=False, server_default="active"),
    sa.Column("confidence", sa.Float, nullable=False),
    sa.Column("created_by", sa.Text, nullable=False),
    sa.Column("valid_from", sa.DateTime(timezone=True), nullable=False),
    sa.Column("valid_to", sa.DateTime(timezone=True), nullable=True),
    sa.Column("supersedes", UUID(as_uuid=False), sa.ForeignKey("core.memory_items.id"), nullable=True),
    sa.Column("content_hash", sa.Text, nullable=False, comment="hash of the item content, for exact dedup"),
    sa.Column("text", sa.Text, nullable=False, comment="rendered text: embedded, and injected into agent context"),
    sa.Column("payload", JSONB, nullable=False, comment="MemoryItem"),
    _created(),
    sa.Column("scope", sa.Text, nullable=True, comment="experiment id: memory never leaks across experiments (M4)"),
    sa.UniqueConstraint("lineage_id", "version", name="uq_memory_items_lineage_version"),
    sa.CheckConstraint(_in("memory_type", MEMORY_TYPES), name="ck_memory_items_type"),
    sa.CheckConstraint(_in("status", MEMORY_STATUSES), name="ck_memory_items_status"),
    sa.CheckConstraint("version >= 1", name="ck_memory_items_version"),
    sa.CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_memory_items_confidence"),
    sa.CheckConstraint("valid_to IS NULL OR valid_to > valid_from", name="ck_memory_items_validity"),
    sa.Index("ix_memory_items_type_status", "memory_type", "status"),
    sa.Index("ix_memory_items_content", "memory_type", "content_hash"),
    sa.Index("ix_memory_items_scope", "scope", "memory_type", "status"),
    schema="core",
    comment="immutable except status and valid_to (active -> superseded/expired/deprecated, audited)",
)

provenance_links = sa.Table(
    "provenance_links",
    metadata,
    sa.Column("item_id", UUID(as_uuid=False), sa.ForeignKey("core.memory_items.id"), primary_key=True),
    sa.Column("source_type", sa.Text, primary_key=True),
    sa.Column("source_id", sa.Text, primary_key=True),
    sa.Column("relation", sa.Text, primary_key=True),
    _created(),
    sa.CheckConstraint(_in("source_type", PROVENANCE_SOURCES), name="ck_provenance_links_source"),
    sa.CheckConstraint(_in("relation", PROVENANCE_RELATIONS), name="ck_provenance_links_relation"),
    schema="core",
    comment="immutable",
)

memory_snapshots = sa.Table(
    "memory_snapshots",
    metadata,
    sa.Column("id", UUID(as_uuid=False), primary_key=True),
    sa.Column("items_hash", sa.Text, nullable=False),
    sa.Column("item_count", sa.Integer, nullable=False),
    _created(),
    schema="core",
    comment="immutable: exactly which item versions a run could see",
)

memory_snapshot_items = sa.Table(
    "memory_snapshot_items",
    metadata,
    sa.Column("snapshot_id", UUID(as_uuid=False), sa.ForeignKey("core.memory_snapshots.id"), primary_key=True),
    sa.Column("item_id", UUID(as_uuid=False), sa.ForeignKey("core.memory_items.id"), primary_key=True),
    schema="core",
    comment="immutable",
)

retrieval_logs = sa.Table(
    "retrieval_logs",
    metadata,
    sa.Column("id", UUID(as_uuid=False), primary_key=True, comment="the retrieval_id in context_retrieved events"),
    sa.Column("snapshot_id", UUID(as_uuid=False), sa.ForeignKey("core.memory_snapshots.id"), nullable=True),
    sa.Column("query_text", sa.Text, nullable=False),
    sa.Column("memory_types", ARRAY(sa.Text), nullable=False),
    sa.Column("filters", JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
    sa.Column("k", sa.Integer, nullable=False),
    sa.Column("min_score", sa.Float, nullable=False),
    sa.Column("embedder", sa.Text, nullable=False),
    sa.Column("item_ids", ARRAY(UUID(as_uuid=False)), nullable=False, comment="returned item versions, ranked"),
    sa.Column("scores", ARRAY(sa.Float), nullable=False),
    sa.Column("requested_by", sa.Text, nullable=False, server_default=sa.text("current_user")),
    _created(),
    sa.CheckConstraint("cardinality(item_ids) = cardinality(scores)", name="ck_retrieval_logs_lengths"),
    schema="core",
    comment="immutable; every retrieval is logged (KU and retrieval quality)",
)

# ------------------------------------------------------------------ skills (core, M4)

SKILL_STATUSES = tuple(SkillValidationStatus)
TRIAL_ARMS = ("with", "without")

skills = sa.Table(
    "skills",
    metadata,
    sa.Column("id", UUID(as_uuid=False), primary_key=True, comment="one row per skill version (Skill.skill_id)"),
    sa.Column("lineage_id", UUID(as_uuid=False), nullable=False),
    sa.Column("version", sa.Integer, nullable=False),
    sa.Column("name", sa.Text, nullable=False),
    sa.Column("status", sa.Text, nullable=False, server_default="proposed"),
    sa.Column("created_by", sa.Text, nullable=False),
    sa.Column("payload", JSONB, nullable=False, comment="Skill (as proposed; the status column is authoritative)"),
    _created(),
    sa.Column("scope", sa.Text, nullable=True, comment="experiment id"),
    sa.UniqueConstraint("lineage_id", "version", name="uq_skills_lineage_version"),
    sa.CheckConstraint(_in("status", SKILL_STATUSES), name="ck_skills_status"),
    sa.CheckConstraint("version >= 1", name="ck_skills_version"),
    sa.Index("ix_skills_status", "status"),
    schema="core",
    comment="immutable except status; lifecycle transitions guarded by trigger (ADR-023)",
)

skill_evidence = sa.Table(
    "skill_evidence",
    metadata,
    sa.Column("skill_id", UUID(as_uuid=False), sa.ForeignKey("core.skills.id"), primary_key=True),
    sa.Column("source_type", sa.Text, primary_key=True),
    sa.Column("source_id", sa.Text, primary_key=True),
    sa.Column("relation", sa.Text, primary_key=True),
    _created(),
    sa.CheckConstraint(_in("source_type", PROVENANCE_SOURCES), name="ck_skill_evidence_source"),
    sa.CheckConstraint(_in("relation", PROVENANCE_RELATIONS), name="ck_skill_evidence_relation"),
    schema="core",
    comment="immutable; every skill must have evidence (deferred check)",
)

skill_trials = sa.Table(
    "skill_trials",
    metadata,
    sa.Column("id", UUID(as_uuid=False), primary_key=True),
    sa.Column("skill_id", UUID(as_uuid=False), sa.ForeignKey("core.skills.id"), nullable=False),
    sa.Column("decision", sa.Text, nullable=False),
    sa.Column("paired_diff", sa.Float, nullable=False),
    sa.Column("rule_hash", sa.Text, nullable=False, comment="content hash of the pre-registered TrialRule"),
    sa.Column("payload", JSONB, nullable=False, comment="SkillTrial"),
    _created(),
    sa.CheckConstraint("decision IN ('validated', 'rejected')", name="ck_skill_trials_decision"),
    sa.CheckConstraint("paired_diff >= -1 AND paired_diff <= 1", name="ck_skill_trials_diff"),
    sa.Index("ix_skill_trials_skill", "skill_id"),
    schema="core",
    comment="immutable: the evidence a skill was validated or rejected on",
)

skill_trial_runs = sa.Table(
    "skill_trial_runs",
    metadata,
    sa.Column("trial_id", UUID(as_uuid=False), sa.ForeignKey("core.skill_trials.id"), primary_key=True),
    sa.Column("trajectory_id", UUID(as_uuid=False), sa.ForeignKey("core.trajectories.id"), primary_key=True),
    sa.Column("arm", sa.Text, nullable=False),
    sa.Column("task_id", sa.Text, nullable=False),
    sa.CheckConstraint(_in("arm", TRIAL_ARMS), name="ck_skill_trial_runs_arm"),
    schema="core",
    comment="immutable; the paired skill-trial runs behind a trial",
)

skill_snapshots = sa.Table(
    "skill_snapshots",
    metadata,
    sa.Column("id", UUID(as_uuid=False), primary_key=True),
    sa.Column("items_hash", sa.Text, nullable=False),
    sa.Column("item_count", sa.Integer, nullable=False),
    _created(),
    schema="core",
    comment="immutable: exactly which validated skill versions a run could invoke",
)

skill_snapshot_items = sa.Table(
    "skill_snapshot_items",
    metadata,
    sa.Column("snapshot_id", UUID(as_uuid=False), sa.ForeignKey("core.skill_snapshots.id"), primary_key=True),
    sa.Column("skill_id", UUID(as_uuid=False), sa.ForeignKey("core.skills.id"), primary_key=True),
    schema="core",
    comment="immutable; only validated skills",
)

# ------------------------------------------------------------------ candidates (core, M5)

STRATEGY_ARMS = tuple(StrategyArm)
RISK_LEVELS = tuple(RiskLevel)
APPROVAL_STATES = tuple(ApprovalState)
CANDIDATE_STATUSES = tuple(CandidateStatus)

candidates = sa.Table(
    "candidates",
    metadata,
    sa.Column("id", UUID(as_uuid=False), primary_key=True, comment="Candidate.candidate_id"),
    sa.Column("scope", sa.Text, nullable=True, comment="experiment id"),
    sa.Column("choice_id", sa.Text, nullable=True),
    sa.Column("parent_version_hash", sa.Text, sa.ForeignKey("core.agent_versions.content_hash"), nullable=False),
    sa.Column("child_version_hash", sa.Text, sa.ForeignKey("core.agent_versions.content_hash"), nullable=True),
    sa.Column("strategy", sa.Text, nullable=False),
    sa.Column("risk_level", sa.Text, nullable=False),
    sa.Column("approval_state", sa.Text, nullable=False),
    sa.Column("status", sa.Text, nullable=False),
    sa.Column("invalid_reason", sa.Text, nullable=True),
    sa.Column("git_commit", sa.Text, nullable=True, comment="commit of the child on its harness-store branch"),
    sa.Column("approval_note", sa.Text, nullable=True, comment="set with the human approval decision"),
    sa.Column("created_by", sa.Text, nullable=False),
    sa.Column("payload", JSONB, nullable=False, comment="Candidate as recorded (status columns are authoritative)"),
    _created(),
    sa.Column("generation_cost_usd", sa.Float, nullable=True, comment="measured; required with a choice_id (M7)"),
    sa.CheckConstraint("generation_cost_usd >= 0", name="ck_candidates_generation_cost"),
    sa.Index("ix_candidates_choice", "choice_id"),
    sa.CheckConstraint(_in("strategy", STRATEGY_ARMS), name="ck_candidates_strategy"),
    sa.CheckConstraint(_in("risk_level", RISK_LEVELS), name="ck_candidates_risk"),
    sa.CheckConstraint(_in("approval_state", APPROVAL_STATES), name="ck_candidates_approval"),
    sa.CheckConstraint(_in("status", CANDIDATE_STATUSES), name="ck_candidates_status"),
    sa.CheckConstraint(
        "(status = 'invalid') = (child_version_hash IS NULL) AND (status = 'invalid') = (invalid_reason IS NOT NULL)",
        name="ck_candidates_invalid",
    ),
    sa.Index("ix_candidates_parent", "parent_version_hash"),
    sa.Index("ix_candidates_scope_status", "scope", "status"),
    schema="core",
    comment="the archive: every candidate, invalid and rejected ones too; lifecycle guarded by trigger (ADR-024)",
)

# ------------------------------------------------------------------ promotion gate (M6)

PROMOTION_KINDS = tuple(PromotionKind)

promotions = sa.Table(
    "promotions",
    metadata,
    sa.Column("id", UUID(as_uuid=False), primary_key=True, comment="Promotion.promotion_id"),
    sa.Column("kind", sa.Text, nullable=False),
    sa.Column("experiment_id", sa.Text, nullable=False),
    sa.Column("agent_id", UUID(as_uuid=False), sa.ForeignKey("core.agents.id"), nullable=False),
    sa.Column("candidate_id", UUID(as_uuid=False), sa.ForeignKey("core.candidates.id"), nullable=True),
    sa.Column("from_version_hash", sa.Text, sa.ForeignKey("core.agent_versions.content_hash"), nullable=True),
    sa.Column("to_version_hash", sa.Text, sa.ForeignKey("core.agent_versions.content_hash"), nullable=False),
    sa.Column("comparison_ids", ARRAY(UUID(as_uuid=False)), nullable=False),
    sa.Column("rule_hash", sa.Text, nullable=True),
    sa.Column("reason", sa.Text, nullable=False),
    sa.Column("actor", sa.Text, nullable=False, server_default=sa.text("current_user")),
    sa.Column(
        "txid", sa.BigInteger, nullable=False, server_default=sa.text("txid_current()"), comment="pairs pointer moves"
    ),
    sa.Column("payload", JSONB, nullable=False, comment="Promotion"),
    _created(),
    sa.CheckConstraint(_in("kind", PROMOTION_KINDS), name="ck_promotions_kind"),
    sa.CheckConstraint("length(btrim(reason)) > 0", name="ck_promotions_reason"),
    sa.Index("ix_promotions_pointer", "experiment_id", "agent_id"),
    sa.Index("ix_promotions_candidate", "candidate_id"),
    schema="core",
    comment="immutable; every promotion, rejection, rollback and initial pointer (ADR-025)",
)

# ------------------------------------------------------------------ REPO meta-learner (M7)

ALGORITHMS = tuple(SelectorAlgorithm)
POLICY_CHANGES = tuple(PolicyChangeKind)

learning_policies = sa.Table(
    "learning_policies",
    metadata,
    sa.Column("id", UUID(as_uuid=False), primary_key=True, comment="LearningPolicyRecord.policy_id"),
    sa.Column("family", sa.Text, nullable=False, comment="experiment id"),
    sa.Column("version", sa.Integer, nullable=False),
    sa.Column("kind", sa.Text, nullable=False),
    sa.Column("parent_id", UUID(as_uuid=False), sa.ForeignKey("core.learning_policies.id"), nullable=True),
    sa.Column("algorithm", sa.Text, nullable=False),
    sa.Column("selector", JSONB, nullable=False, comment="SelectorConfig, frozen per family"),
    sa.Column("feature_spec_hash", sa.Text, nullable=False),
    sa.Column("state_hash", sa.Text, sa.ForeignKey("core.artifacts.sha256"), nullable=False, comment="PolicyState"),
    sa.Column("reward_id", sa.Text, nullable=True, comment="the verified reward an update applied"),
    sa.Column("restored_from", UUID(as_uuid=False), sa.ForeignKey("core.learning_policies.id"), nullable=True),
    sa.Column("reason", sa.Text, nullable=True, comment="why a human rolled the policy back"),
    sa.Column("actor", sa.Text, nullable=False, server_default=sa.text("current_user")),
    sa.Column("payload", JSONB, nullable=False, comment="LearningPolicyRecord"),
    _created(),
    sa.UniqueConstraint("family", "version", name="uq_learning_policies_version"),
    sa.CheckConstraint(_in("kind", POLICY_CHANGES), name="ck_learning_policies_kind"),
    sa.CheckConstraint(_in("algorithm", ALGORITHMS), name="ck_learning_policies_algorithm"),
    schema="core",
    comment="immutable append-only chain per family; the latest version is the current policy (ADR-026)",
)

strategy_choices = sa.Table(
    "strategy_choices",
    metadata,
    sa.Column("id", UUID(as_uuid=False), primary_key=True, comment="StrategyChoice.choice_id"),
    sa.Column("learning_policy_id", UUID(as_uuid=False), sa.ForeignKey("core.learning_policies.id"), nullable=False),
    sa.Column("experiment_id", sa.Text, nullable=False),
    sa.Column("generation", sa.Integer, nullable=False),
    sa.Column("arm", sa.Text, nullable=False),
    sa.Column("propensity", sa.Float, nullable=False),
    sa.Column("rng_seed", sa.BigInteger, nullable=False),
    sa.Column("payload", JSONB, nullable=False, comment="StrategyChoice"),
    _created(),
    sa.UniqueConstraint("experiment_id", "generation", name="uq_strategy_choices_generation"),
    sa.CheckConstraint(_in("arm", STRATEGY_ARMS), name="ck_strategy_choices_arm"),
    sa.CheckConstraint("propensity > 0 AND propensity <= 1", name="ck_strategy_choices_propensity"),
    sa.CheckConstraint("generation >= 0", name="ck_strategy_choices_generation"),
    schema="core",
    comment="immutable; one choice per experiment and generation, made by the current policy",
)

verified_rewards = sa.Table(
    "verified_rewards",
    metadata,
    sa.Column("id", sa.Text, primary_key=True, comment="VerifiedReward.reward_id"),
    sa.Column("choice_id", UUID(as_uuid=False), sa.ForeignKey("core.strategy_choices.id"), nullable=False),
    sa.Column("comparison_ids", ARRAY(UUID(as_uuid=False)), nullable=False, comment="sealed.evaluation_comparisons"),
    sa.Column("reward", sa.Float, nullable=False),
    sa.Column("cost_usd", sa.Float, nullable=False, comment="generation plus evaluation of all its candidates"),
    sa.Column("config", JSONB, nullable=False, comment="RewardConfig, frozen per experiment"),
    sa.Column("actor", sa.Text, nullable=False, server_default=sa.text("current_user")),
    sa.Column("payload", JSONB, nullable=False, comment="VerifiedReward"),
    _created(),
    sa.UniqueConstraint("choice_id", name="uq_verified_rewards_choice"),
    schema="core",
    comment="immutable; written by the evaluation plane only, recomputed by trigger, readable by the learner",
)

improvement_episodes = sa.table(
    "improvement_episodes",
    sa.column("choice_id", UUID(as_uuid=False)),
    sa.column("experiment_id", sa.Text),
    sa.column("generation", sa.Integer),
    sa.column("arm", sa.Text),
    sa.column("learning_policy_id", UUID(as_uuid=False)),
    sa.column("candidate_ids", ARRAY(UUID(as_uuid=False))),
    sa.column("promoted_candidate_id", UUID(as_uuid=False)),
    sa.column("reward_id", sa.Text),
    sa.column("reward", sa.Float),
    sa.column("cost_usd", sa.Float),
    sa.column("reward_components", JSONB),
    sa.column("created_at", sa.DateTime(timezone=True)),
    schema="core",
)
"""Improvement memory: a view over choices, their candidates and rewards, so it can never disagree with them."""

IMMUTABLE_TABLES: tuple[str, ...] = (
    "core.model_configs",
    "core.agent_versions",
    "core.agent_lineage",
    "audit.audit_log",
    "core.artifacts",
    "core.trajectory_model_configs",
    "core.trajectory_events",
    "sealed.artifacts",
    "sealed.trajectory_model_configs",
    "sealed.trajectory_events",
    "core.experience_clusters",
    "core.cluster_members",
    "core.provenance_links",
    "core.memory_snapshots",
    "core.memory_snapshot_items",
    "core.retrieval_logs",
    "core.skill_evidence",
    "core.skill_trials",
    "core.skill_trial_runs",
    "core.skill_snapshots",
    "core.skill_snapshot_items",
    "sealed.promotion_rules",
    "sealed.benchmark_runs",
    "sealed.task_evaluations",
    "sealed.evaluation_comparisons",
    "core.promotions",
    "core.learning_policies",
    "core.strategy_choices",
    "core.verified_rewards",
    "sealed.experiments",
    "sealed.experiment_steps",
    "sealed.experiment_results",
)
"""Tables whose rows can never be updated or deleted (trigger ``core.reject_mutation``). Trajectories are guarded
separately: updatable only while unfinalized, and only in their end-of-run columns. Experiences (status only) and
memory items (status and valid_to only) and skills (status only) are guarded by their own triggers."""
