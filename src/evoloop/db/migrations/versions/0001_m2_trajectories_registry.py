"""M2: schemas core/sealed/audit, trajectories, artifacts, registry, immutability triggers, roles and grants.

Revision ID: 0001_m2
Revises:
Create Date: 2026-12-26

Frozen snapshot: enum values and table shapes are literals here, never imported, so later contract changes cannot
silently alter what this revision creates.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID

revision: str = "0001_m2"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

SHA256 = r"^sha256:[0-9a-f]{64}$"
WORKLOADS = ("coder", "analyzer", "skill_extractor", "improver", "meta_worker")
OUTCOMES = ("finished", "agent_error", "env_error", "budget_exceeded", "safety_stop")
CORE_PURPOSES = ("train", "skill_trial", "pilot")
SEALED_PURPOSES = ("selection_eval", "test_eval")
ORIGINS = ("seed", "evolution", "manual", "rollback")
RELATIONS = ("mutation", "manual", "rollback")
SCHEMAS = ("core", "sealed", "audit")
IMMUTABLE = (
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


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


def _created() -> sa.Column[object]:
    return sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now())


def _tables(md: sa.MetaData) -> None:
    sa.Table(
        "model_configs",
        md,
        sa.Column("id", UUID(as_uuid=False), primary_key=True),
        sa.Column("content_hash", sa.Text, nullable=False, unique=True),
        sa.Column("workload", sa.Text, nullable=False),
        sa.Column("provider", sa.Text, nullable=False),
        sa.Column("model_id", sa.Text, nullable=False),
        sa.Column("params", JSONB, nullable=False, comment="ModelConfig (full validated dump)"),
        sa.Column("pricing_version", sa.Text, nullable=False),
        _created(),
        sa.CheckConstraint(f"content_hash ~ '{SHA256}'", name="ck_model_configs_hash"),
        sa.CheckConstraint(_in("workload", WORKLOADS), name="ck_model_configs_workload"),
        schema="core",
        comment="immutable",
    )
    sa.Table(
        "agents",
        md,
        sa.Column("id", UUID(as_uuid=False), primary_key=True),
        sa.Column("name", sa.Text, nullable=False, unique=True),
        sa.Column("description", sa.Text, nullable=False, server_default=""),
        sa.Column("experiment_id", sa.Text, nullable=True),
        _created(),
        schema="core",
    )
    sa.Table(
        "agent_versions",
        md,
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
        sa.CheckConstraint(_in("origin", ORIGINS), name="ck_agent_versions_origin"),
        sa.CheckConstraint("generation >= 0", name="ck_agent_versions_generation"),
        schema="core",
        comment="immutable",
    )
    sa.Table(
        "agent_lineage",
        md,
        sa.Column("parent_version_id", UUID(as_uuid=False), sa.ForeignKey("core.agent_versions.id"), primary_key=True),
        sa.Column("child_version_id", UUID(as_uuid=False), sa.ForeignKey("core.agent_versions.id"), primary_key=True),
        sa.Column("candidate_id", UUID(as_uuid=False), nullable=True),
        sa.Column("relation", sa.Text, nullable=False),
        _created(),
        sa.CheckConstraint("parent_version_id <> child_version_id", name="ck_agent_lineage_distinct"),
        sa.CheckConstraint(_in("relation", RELATIONS), name="ck_agent_lineage_relation"),
        schema="core",
        comment="immutable",
    )
    sa.Table(
        "active_pointers",
        md,
        sa.Column("experiment_id", sa.Text, primary_key=True),
        sa.Column("agent_id", UUID(as_uuid=False), sa.ForeignKey("core.agents.id"), primary_key=True),
        sa.Column("version_id", UUID(as_uuid=False), sa.ForeignKey("core.agent_versions.id"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        schema="core",
        comment="mutable; every change is mirrored to audit.audit_log by trigger",
    )
    sa.Table(
        "audit_log",
        md,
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
    for schema, purposes in (("core", CORE_PURPOSES), ("sealed", SEALED_PURPOSES)):
        _trajectory_tables(md, schema, purposes)


def _trajectory_tables(md: sa.MetaData, schema: str, purposes: tuple[str, ...]) -> None:
    sa.Table(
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
    sa.Table(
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
        sa.CheckConstraint("outcome IS NULL OR " + _in("outcome", OUTCOMES), name=f"ck_{schema}_trajectories_outcome"),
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
    sa.Table(
        "trajectory_model_configs",
        md,
        sa.Column("trajectory_id", UUID(as_uuid=False), sa.ForeignKey(f"{schema}.trajectories.id"), primary_key=True),
        sa.Column("workload", sa.Text, primary_key=True),
        sa.Column("model_config_hash", sa.Text, sa.ForeignKey("core.model_configs.content_hash"), nullable=False),
        sa.CheckConstraint(_in("workload", WORKLOADS), name=f"ck_{schema}_tmc_workload"),
        schema=schema,
        comment="immutable",
    )
    sa.Table(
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


FUNCTIONS = r"""
CREATE FUNCTION core.reject_mutation() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'immutable: % on %.% is not allowed', TG_OP, TG_TABLE_SCHEMA, TG_TABLE_NAME
        USING ERRCODE = 'EV001';
END $$

CREATE FUNCTION core.guard_trajectory() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    ok boolean;
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'immutable: trajectories cannot be deleted' USING ERRCODE = 'EV001';
    END IF;
    IF TG_OP = 'INSERT' THEN
        IF NEW.finalized THEN
            RAISE EXCEPTION 'a trajectory is inserted unfinalized, then finalized after its events'
                USING ERRCODE = 'EV002';
        END IF;
        RETURN NEW;
    END IF;
    IF OLD.finalized THEN
        RAISE EXCEPTION 'immutable: trajectory % is finalized', OLD.id USING ERRCODE = 'EV001';
    END IF;
    IF (NEW.id, NEW.schema_version, NEW.task_id, NEW.agent_version_hash, NEW.learning_policy_id,
        NEW.memory_snapshot_id, NEW.experiment_id, NEW.purpose, NEW.seed, NEW.repeat_idx, NEW.repository,
        NEW.limits, NEW.started_at, NEW.created_at)
       IS DISTINCT FROM
       (OLD.id, OLD.schema_version, OLD.task_id, OLD.agent_version_hash, OLD.learning_policy_id,
        OLD.memory_snapshot_id, OLD.experiment_id, OLD.purpose, OLD.seed, OLD.repeat_idx, OLD.repository,
        OLD.limits, OLD.started_at, OLD.created_at) THEN
        RAISE EXCEPTION 'immutable: only the end-of-run columns of trajectory % can change', OLD.id
            USING ERRCODE = 'EV001';
    END IF;
    IF NEW.finalized THEN
        EXECUTE format(
            'SELECT EXISTS (SELECT 1 FROM %I.trajectory_events e WHERE e.trajectory_id = $1'
            ' AND e.type = ''task_completed'''
            ' AND e.seq = (SELECT max(seq) FROM %I.trajectory_events WHERE trajectory_id = $1))',
            TG_TABLE_SCHEMA, TG_TABLE_SCHEMA) INTO ok USING NEW.id;
        IF NOT ok THEN
            RAISE EXCEPTION 'trajectory % must end with task_completed to be finalized', NEW.id
                USING ERRCODE = 'EV002';
        END IF;
    END IF;
    RETURN NEW;
END $$

CREATE FUNCTION core.guard_event() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    fin boolean;
    n integer;
    missing text;
BEGIN
    EXECUTE format('SELECT finalized FROM %I.trajectories WHERE id = $1 FOR SHARE', TG_TABLE_SCHEMA)
        INTO fin USING NEW.trajectory_id;
    IF fin IS NULL THEN
        RAISE EXCEPTION 'unknown trajectory %', NEW.trajectory_id USING ERRCODE = 'EV002';
    END IF;
    IF fin THEN
        RAISE EXCEPTION 'immutable: trajectory % is finalized', NEW.trajectory_id USING ERRCODE = 'EV001';
    END IF;
    IF TG_TABLE_NAME = 'trajectory_events' THEN
        EXECUTE format('SELECT count(*) FROM %I.trajectory_events WHERE trajectory_id = $1', TG_TABLE_SCHEMA)
            INTO n USING NEW.trajectory_id;
        IF NEW.seq <> n THEN
            RAISE EXCEPTION 'event seq % of trajectory % is not contiguous (expected %)', NEW.seq,
                NEW.trajectory_id, n USING ERRCODE = 'EV002';
        END IF;
        EXECUTE format(
            'SELECT r FROM unnest($1::text[]) AS r'
            ' WHERE NOT EXISTS (SELECT 1 FROM %I.artifacts a WHERE a.sha256 = r) LIMIT 1',
            TG_TABLE_SCHEMA) INTO missing USING NEW.artifact_refs;
        IF missing IS NOT NULL THEN
            RAISE EXCEPTION 'event % of trajectory % refers to unregistered artifact %', NEW.seq,
                NEW.trajectory_id, missing USING ERRCODE = 'EV002';
        END IF;
    END IF;
    RETURN NEW;
END $$

CREATE FUNCTION core.audit_pointer() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    row_old core.active_pointers;
    row_new core.active_pointers;
BEGIN
    IF TG_OP IN ('UPDATE', 'DELETE') THEN row_old := OLD; END IF;
    IF TG_OP IN ('INSERT', 'UPDATE') THEN row_new := NEW; END IF;
    INSERT INTO audit.audit_log (action, entity_type, entity_id, details)
    VALUES (
        'active_pointer.' || lower(TG_OP),
        'active_pointer',
        coalesce(row_new.experiment_id, row_old.experiment_id) || '/'
            || coalesce(row_new.agent_id, row_old.agent_id)::text,
        jsonb_build_object('from_version_id', row_old.version_id, 'to_version_id', row_new.version_id)
    );
    RETURN NULL;
END $$
"""

ROLES = r"""
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'evoloop_learner') THEN
        CREATE ROLE evoloop_learner NOLOGIN;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'evoloop_eval') THEN
        CREATE ROLE evoloop_eval NOLOGIN;
    END IF;
END $$
"""

GRANTS = """
GRANT USAGE ON SCHEMA core, audit TO evoloop_learner;
GRANT SELECT, INSERT ON ALL TABLES IN SCHEMA core TO evoloop_learner;
GRANT UPDATE ON core.trajectories, core.agents, core.active_pointers TO evoloop_learner;
GRANT DELETE ON core.active_pointers TO evoloop_learner;
GRANT INSERT ON audit.audit_log TO evoloop_learner;

GRANT USAGE ON SCHEMA core, sealed, audit TO evoloop_eval;
GRANT SELECT ON ALL TABLES IN SCHEMA core TO evoloop_eval;
GRANT SELECT, INSERT ON ALL TABLES IN SCHEMA sealed TO evoloop_eval;
GRANT UPDATE ON sealed.trajectories TO evoloop_eval;
GRANT INSERT ON audit.audit_log TO evoloop_eval;
"""


def _sql(statement: str) -> None:
    """One statement per call, sent verbatim (asyncpg prepares each statement; no client-side parameter parsing)."""
    op.get_bind().exec_driver_sql(statement)


def _statements(script: str) -> list[str]:
    """Split on lines that start a new top-level statement (function bodies are dollar-quoted and indented)."""
    out: list[str] = []
    for line in script.strip().splitlines():
        if line.startswith(("CREATE FUNCTION", "GRANT", "DO $$")) or not out:
            out.append(line)
        else:
            out[-1] += "\n" + line
    return [s.strip() for s in out if s.strip()]


def upgrade() -> None:
    for schema in SCHEMAS:
        _sql(f"CREATE SCHEMA {schema}")
    md = sa.MetaData()
    _tables(md)
    md.create_all(op.get_bind())
    for statement in _statements(FUNCTIONS):
        _sql(statement)
    for table in IMMUTABLE:
        name = table.replace(".", "_")
        _sql(
            f"CREATE TRIGGER {name}_immutable BEFORE UPDATE OR DELETE ON {table}"
            " FOR EACH ROW EXECUTE FUNCTION core.reject_mutation()"
        )
        _sql(
            f"CREATE TRIGGER {name}_no_truncate BEFORE TRUNCATE ON {table}"
            " FOR EACH STATEMENT EXECUTE FUNCTION core.reject_mutation()"
        )
    for schema in ("core", "sealed"):
        _sql(
            f"CREATE TRIGGER {schema}_trajectories_guard BEFORE INSERT OR UPDATE OR DELETE ON {schema}.trajectories"
            " FOR EACH ROW EXECUTE FUNCTION core.guard_trajectory()"
        )
        _sql(
            f"CREATE TRIGGER {schema}_trajectories_no_truncate BEFORE TRUNCATE ON {schema}.trajectories"
            " FOR EACH STATEMENT EXECUTE FUNCTION core.reject_mutation()"
        )
        for child in ("trajectory_events", "trajectory_model_configs"):
            _sql(
                f"CREATE TRIGGER {schema}_{child}_guard BEFORE INSERT ON {schema}.{child}"
                " FOR EACH ROW EXECUTE FUNCTION core.guard_event()"
            )
    _sql(
        "CREATE TRIGGER core_active_pointers_audit AFTER INSERT OR UPDATE OR DELETE ON core.active_pointers"
        " FOR EACH ROW EXECUTE FUNCTION core.audit_pointer()"
    )
    for statement in _statements(ROLES) + _statements(GRANTS):
        _sql(statement.rstrip(";"))


def downgrade() -> None:
    # Roles are cluster-wide and may hold privileges in other databases, so they are left in place.
    for schema in reversed(SCHEMAS):
        _sql(f"DROP SCHEMA {schema} CASCADE")
