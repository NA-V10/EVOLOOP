"""M4: skills, their evidence, paired skill trials and skill snapshots; experiment scopes; overlay versions.

Revision ID: 0003_m4
Revises: 0002_m3
Create Date: 2026-12-26

Frozen snapshot: enum values are literals here, never imported.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision: str = "0003_m4"
down_revision: str | Sequence[str] | None = "0002_m3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

SKILL_STATUSES = ("proposed", "in_trial", "validated", "rejected", "deprecated", "rolled_back")
SOURCES = ("trajectory", "experience", "cluster", "knowledge", "skill", "candidate", "improvement_episode")
RELATIONS = ("derived_from", "supports", "contradicts")
ARMS = ("with", "without")
OLD_ORIGINS = ("seed", "evolution", "manual", "rollback")
OLD_RELATIONS = ("mutation", "manual", "rollback")
ORIGINS = (*OLD_ORIGINS, "overlay")
RELATIONS_LINEAGE = (*OLD_RELATIONS, "overlay")
IMMUTABLE = (
    "core.skill_evidence",
    "core.skill_trials",
    "core.skill_trial_runs",
    "core.skill_snapshots",
    "core.skill_snapshot_items",
)
TABLES = (
    "core.skill_snapshot_items",
    "core.skill_snapshots",
    "core.skill_trial_runs",
    "core.skill_trials",
    "core.skill_evidence",
    "core.skills",
)


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


def _created() -> sa.Column[object]:
    return sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now())


def _tables(md: sa.MetaData) -> None:
    sa.Table("trajectories", md, sa.Column("id", UUID(as_uuid=False), primary_key=True), schema="core")
    sa.Table(
        "skills",
        md,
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
    sa.Table(
        "skill_evidence",
        md,
        sa.Column("skill_id", UUID(as_uuid=False), sa.ForeignKey("core.skills.id"), primary_key=True),
        sa.Column("source_type", sa.Text, primary_key=True),
        sa.Column("source_id", sa.Text, primary_key=True),
        sa.Column("relation", sa.Text, primary_key=True),
        _created(),
        sa.CheckConstraint(_in("source_type", SOURCES), name="ck_skill_evidence_source"),
        sa.CheckConstraint(_in("relation", RELATIONS), name="ck_skill_evidence_relation"),
        schema="core",
        comment="immutable; every skill must have evidence (deferred check)",
    )
    sa.Table(
        "skill_trials",
        md,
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
    sa.Table(
        "skill_trial_runs",
        md,
        sa.Column("trial_id", UUID(as_uuid=False), sa.ForeignKey("core.skill_trials.id"), primary_key=True),
        sa.Column("trajectory_id", UUID(as_uuid=False), sa.ForeignKey("core.trajectories.id"), primary_key=True),
        sa.Column("arm", sa.Text, nullable=False),
        sa.Column("task_id", sa.Text, nullable=False),
        sa.CheckConstraint(_in("arm", ARMS), name="ck_skill_trial_runs_arm"),
        schema="core",
        comment="immutable; the paired skill-trial runs behind a trial",
    )
    sa.Table(
        "skill_snapshots",
        md,
        sa.Column("id", UUID(as_uuid=False), primary_key=True),
        sa.Column("items_hash", sa.Text, nullable=False),
        sa.Column("item_count", sa.Integer, nullable=False),
        _created(),
        schema="core",
        comment="immutable: exactly which validated skill versions a run could invoke",
    )
    sa.Table(
        "skill_snapshot_items",
        md,
        sa.Column("snapshot_id", UUID(as_uuid=False), sa.ForeignKey("core.skill_snapshots.id"), primary_key=True),
        sa.Column("skill_id", UUID(as_uuid=False), sa.ForeignKey("core.skills.id"), primary_key=True),
        schema="core",
        comment="immutable; only validated skills",
    )


FUNCTIONS = (
    r"""
CREATE FUNCTION core.guard_skill() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'immutable: skills cannot be deleted' USING ERRCODE = 'EV001';
    END IF;
    IF TG_OP = 'INSERT' THEN
        IF NEW.status <> 'proposed' THEN
            RAISE EXCEPTION 'a new skill is proposed' USING ERRCODE = 'EV002';
        END IF;
        IF NEW.version > 1 AND NOT EXISTS (
            SELECT 1 FROM core.skills WHERE lineage_id = NEW.lineage_id AND version = NEW.version - 1
        ) THEN
            RAISE EXCEPTION 'skill version % of lineage % has no previous version', NEW.version, NEW.lineage_id
                USING ERRCODE = 'EV002';
        END IF;
        RETURN NEW;
    END IF;
    IF (to_jsonb(NEW) - 'status') IS DISTINCT FROM (to_jsonb(OLD) - 'status') THEN
        RAISE EXCEPTION 'immutable: only the status of skill % can change', OLD.id USING ERRCODE = 'EV001';
    END IF;
    IF NEW.status = OLD.status THEN
        RETURN NEW;
    END IF;
    IF NOT ((OLD.status = 'proposed' AND NEW.status = 'in_trial')
         OR (OLD.status = 'in_trial' AND NEW.status IN ('validated', 'rejected'))
         OR (OLD.status = 'validated' AND NEW.status IN ('deprecated', 'rolled_back'))) THEN
        RAISE EXCEPTION 'skill status cannot move from % to %', OLD.status, NEW.status USING ERRCODE = 'EV001';
    END IF;
    IF NEW.status IN ('validated', 'rejected') AND NOT EXISTS (
        SELECT 1 FROM core.skill_trials WHERE skill_id = NEW.id AND decision = NEW.status
    ) THEN
        RAISE EXCEPTION 'skill % can be % only by a recorded trial with that decision', NEW.id, NEW.status
            USING ERRCODE = 'EV002';
    END IF;
    RETURN NEW;
END $$
""",
    r"""
CREATE FUNCTION core.audit_skill() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.status IS DISTINCT FROM OLD.status THEN
        INSERT INTO audit.audit_log (action, entity_type, entity_id, details)
        VALUES ('skill.' || NEW.status, 'skill', NEW.id::text,
                jsonb_build_object('from_status', OLD.status, 'to_status', NEW.status));
    END IF;
    RETURN NULL;
END $$
""",
    r"""
CREATE FUNCTION core.require_skill_evidence() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM core.skill_evidence WHERE skill_id = NEW.id) THEN
        RAISE EXCEPTION 'skill % has no evidence', NEW.id USING ERRCODE = 'EV002';
    END IF;
    RETURN NULL;
END $$
""",
    r"""
CREATE FUNCTION core.guard_skill_source() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    -- memory or evidence citing a skill: the skill must exist; procedural memory may cite only a validated one
    IF NEW.source_type = 'skill' THEN
        IF TG_TABLE_NAME = 'provenance_links' THEN
            IF NOT EXISTS (SELECT 1 FROM core.skills WHERE id::text = NEW.source_id AND status = 'validated') THEN
                RAISE EXCEPTION 'memory may cite only a validated skill, not %', NEW.source_id
                    USING ERRCODE = 'EV002';
            END IF;
        ELSIF NOT EXISTS (SELECT 1 FROM core.skills WHERE id::text = NEW.source_id) THEN
            RAISE EXCEPTION 'skill % does not exist', NEW.source_id USING ERRCODE = 'EV002';
        END IF;
    END IF;
    RETURN NEW;
END $$
""",
    r"""
CREATE FUNCTION core.guard_skill_trial() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    s core.skills;
BEGIN
    SELECT * INTO s FROM core.skills WHERE id = NEW.skill_id;
    IF s.status IS DISTINCT FROM 'in_trial' THEN
        RAISE EXCEPTION 'skill % is not in trial', NEW.skill_id USING ERRCODE = 'EV002';
    END IF;
    IF (NEW.payload ->> 'skill_version')::int IS DISTINCT FROM s.version
       OR NEW.payload ->> 'decision' IS DISTINCT FROM NEW.decision THEN
        RAISE EXCEPTION 'trial % does not match its skill version or decision', NEW.id USING ERRCODE = 'EV002';
    END IF;
    RETURN NEW;
END $$
""",
    r"""
CREATE FUNCTION core.guard_skill_trial_run() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM core.trajectories
        WHERE id = NEW.trajectory_id AND finalized AND purpose = 'skill_trial' AND task_id = NEW.task_id
    ) THEN
        RAISE EXCEPTION 'trial run % is not a finalized skill_trial run of task %', NEW.trajectory_id, NEW.task_id
            USING ERRCODE = 'EV002';
    END IF;
    RETURN NEW;
END $$
""",
    r"""
CREATE FUNCTION core.guard_skill_snapshot_item() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM core.skills WHERE id = NEW.skill_id AND status = 'validated') THEN
        RAISE EXCEPTION 'skill snapshots hold validated skills only, not %', NEW.skill_id USING ERRCODE = 'EV002';
    END IF;
    RETURN NEW;
END $$
""",
)

TRIGGERS = (
    "CREATE TRIGGER core_skills_guard BEFORE INSERT OR UPDATE OR DELETE ON core.skills"
    " FOR EACH ROW EXECUTE FUNCTION core.guard_skill()",
    "CREATE TRIGGER core_skills_no_truncate BEFORE TRUNCATE ON core.skills"
    " FOR EACH STATEMENT EXECUTE FUNCTION core.reject_mutation()",
    "CREATE TRIGGER core_skills_audit AFTER UPDATE ON core.skills FOR EACH ROW EXECUTE FUNCTION core.audit_skill()",
    "CREATE CONSTRAINT TRIGGER core_skills_evidence AFTER INSERT ON core.skills"
    " DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION core.require_skill_evidence()",
    "CREATE TRIGGER core_skill_evidence_guard BEFORE INSERT ON core.skill_evidence"
    " FOR EACH ROW EXECUTE FUNCTION core.guard_provenance()",
    "CREATE TRIGGER core_skill_evidence_skill BEFORE INSERT ON core.skill_evidence"
    " FOR EACH ROW EXECUTE FUNCTION core.guard_skill_source()",
    "CREATE TRIGGER core_provenance_links_skill BEFORE INSERT ON core.provenance_links"
    " FOR EACH ROW EXECUTE FUNCTION core.guard_skill_source()",
    "CREATE TRIGGER core_skill_trials_guard BEFORE INSERT ON core.skill_trials"
    " FOR EACH ROW EXECUTE FUNCTION core.guard_skill_trial()",
    "CREATE TRIGGER core_skill_trial_runs_guard BEFORE INSERT ON core.skill_trial_runs"
    " FOR EACH ROW EXECUTE FUNCTION core.guard_skill_trial_run()",
    "CREATE TRIGGER core_skill_snapshot_items_guard BEFORE INSERT ON core.skill_snapshot_items"
    " FOR EACH ROW EXECUTE FUNCTION core.guard_skill_snapshot_item()",
)

GRANTS = (
    "GRANT SELECT, INSERT ON " + ", ".join(TABLES) + " TO evoloop_learner",
    "GRANT UPDATE (status) ON core.skills TO evoloop_learner",
    "GRANT SELECT ON " + ", ".join(TABLES) + " TO evoloop_eval",
)


ALTERS = (
    "ALTER TABLE core.memory_items ADD COLUMN scope text",
    "COMMENT ON COLUMN core.memory_items.scope IS 'experiment id: memory never leaks across experiments (M4)'",
    "CREATE INDEX ix_memory_items_scope ON core.memory_items (scope, memory_type, status)",
    "ALTER TABLE core.experience_clusters ADD COLUMN scope text",
    "COMMENT ON COLUMN core.experience_clusters.scope IS 'experiment id: clusters never mix experiments (M4)'",
    "ALTER TABLE core.agent_versions DROP CONSTRAINT ck_agent_versions_origin",
    "ALTER TABLE core.agent_versions ADD CONSTRAINT ck_agent_versions_origin CHECK (" + _in("origin", ORIGINS) + ")",
    "ALTER TABLE core.agent_lineage DROP CONSTRAINT ck_agent_lineage_relation",
    "ALTER TABLE core.agent_lineage ADD CONSTRAINT ck_agent_lineage_relation CHECK ("
    + _in("relation", RELATIONS_LINEAGE)
    + ")",
)
UNALTERS = (
    "ALTER TABLE core.agent_lineage DROP CONSTRAINT ck_agent_lineage_relation",
    "ALTER TABLE core.agent_lineage ADD CONSTRAINT ck_agent_lineage_relation CHECK ("
    + _in("relation", OLD_RELATIONS)
    + ")",
    "ALTER TABLE core.agent_versions DROP CONSTRAINT ck_agent_versions_origin",
    "ALTER TABLE core.agent_versions ADD CONSTRAINT ck_agent_versions_origin CHECK ("
    + _in("origin", OLD_ORIGINS)
    + ")",
    "ALTER TABLE core.experience_clusters DROP COLUMN scope",
    "ALTER TABLE core.memory_items DROP COLUMN scope",
)


def _sql(statement: str) -> None:
    op.get_bind().exec_driver_sql(statement.strip())


def upgrade() -> None:
    md = sa.MetaData()
    _tables(md)
    new = [t for t in md.sorted_tables if t.fullname in TABLES]
    md.create_all(op.get_bind(), tables=new)
    for statement in ALTERS:
        _sql(statement)
    for statement in FUNCTIONS:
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
    for statement in TRIGGERS + GRANTS:
        _sql(statement)


def downgrade() -> None:
    _sql("DROP TRIGGER core_provenance_links_skill ON core.provenance_links")
    for table in TABLES:
        _sql(f"DROP TABLE {table}")
    for name in (
        "guard_skill",
        "audit_skill",
        "require_skill_evidence",
        "guard_skill_source",
        "guard_skill_trial",
        "guard_skill_trial_run",
        "guard_skill_snapshot_item",
    ):
        _sql(f"DROP FUNCTION core.{name}()")
    for statement in UNALTERS:
        _sql(statement)
