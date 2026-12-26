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

from evoloop.contracts.enums import RunOutcome, RunPurpose, Workload

metadata = sa.MetaData()

SHA256 = r"^sha256:[0-9a-f]{64}$"
CORE_PURPOSES = (RunPurpose.TRAIN, RunPurpose.SKILL_TRIAL, RunPurpose.PILOT)
SEALED_PURPOSES = (RunPurpose.SELECTION_EVAL, RunPurpose.TEST_EVAL)
VERSION_ORIGINS = ("seed", "evolution", "manual", "rollback")
LINEAGE_RELATIONS = ("mutation", "manual", "rollback")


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
    sa.Column("candidate_id", UUID(as_uuid=False), nullable=True),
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
)
"""Tables whose rows can never be updated or deleted (trigger ``core.reject_mutation``). Trajectories are guarded
separately: updatable only while unfinalized, and only in their end-of-run columns."""
