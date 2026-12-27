"""M5: the candidate archive, its lifecycle and human approval of high-risk candidates.

Revision ID: 0004_m5
Revises: 0003_m4
Create Date: 2026-12-27

Frozen snapshot: enum values, strategy allow-lists and risk rules are literals here, never imported. The database
re-checks what the evolution engine already checked (defence in depth, ADR-024): a valid candidate may touch only
its strategy's paths, may not understate its risk, and a high-risk one waits for a human decision.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision: str = "0004_m5"
down_revision: str | Sequence[str] | None = "0003_m4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

STRATEGY_ARMS = (
    "episodic_retrieval",
    "semantic_consolidation",
    "skill_extraction",
    "planning_policy",
    "tool_policy",
    "workflow",
    "retrieval_policy",
)
RISK_LEVELS = ("low", "medium", "high")
APPROVAL_STATES = ("not_required", "pending", "approved", "denied")
CANDIDATE_STATUSES = (
    "proposed",
    "awaiting_approval",
    "screening",
    "confirming",
    "promoted",
    "rejected",
    "invalid",
)
ALLOWED_PATHS = (
    ("episodic_retrieval", "/retrieval/episodic"),
    ("semantic_consolidation", "/retrieval/semantic"),
    ("semantic_consolidation", "/instructions/lessons"),
    ("skill_extraction", "/skills"),
    ("skill_extraction", "/retrieval/procedural"),
    ("skill_extraction", "/tools/guidance/invoke_skill"),
    ("planning_policy", "/planning"),
    ("planning_policy", "/instructions/system"),
    ("tool_policy", "/tools"),
    ("workflow", "/workflow"),
    ("retrieval_policy", "/retrieval"),
)
RISK_RULES = (
    ("/tools/permissions", "high"),
    ("/tools/enabled", "high"),
    ("/instructions/system", "medium"),
    ("/workflow", "medium"),
    ("/skills", "medium"),
)
HUMAN_ONLY = ("evoloop_learner", "evoloop_eval")
"""Roles that may never decide an approval."""
TABLES = ("core.candidates",)


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


def _created() -> sa.Column[object]:
    return sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now())


def _tables(md: sa.MetaData) -> None:
    sa.Table("agent_versions", md, sa.Column("content_hash", sa.Text, primary_key=True), schema="core")
    sa.Table(
        "candidates",
        md,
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
        sa.CheckConstraint(_in("strategy", STRATEGY_ARMS), name="ck_candidates_strategy"),
        sa.CheckConstraint(_in("risk_level", RISK_LEVELS), name="ck_candidates_risk"),
        sa.CheckConstraint(_in("approval_state", APPROVAL_STATES), name="ck_candidates_approval"),
        sa.CheckConstraint(_in("status", CANDIDATE_STATUSES), name="ck_candidates_status"),
        sa.CheckConstraint(
            "(status = 'invalid') = (child_version_hash IS NULL)"
            " AND (status = 'invalid') = (invalid_reason IS NOT NULL)",
            name="ck_candidates_invalid",
        ),
        sa.Index("ix_candidates_parent", "parent_version_hash"),
        sa.Index("ix_candidates_scope_status", "scope", "status"),
        schema="core",
        comment="the archive: every candidate, invalid and rejected ones too; lifecycle guarded by trigger (ADR-024)",
    )


def _values(rows: tuple[tuple[str, str], ...]) -> str:
    return ", ".join(f"({a!r}, {b!r})" for a, b in rows)


FUNCTIONS = (
    r"""
CREATE FUNCTION core.candidate_floor_risk(ops jsonb) RETURNS text LANGUAGE sql IMMUTABLE AS $$
    SELECT CASE max(CASE r.risk WHEN 'high' THEN 2 WHEN 'medium' THEN 1 ELSE 0 END)
               WHEN 2 THEN 'high' WHEN 1 THEN 'medium' ELSE 'low' END
    FROM jsonb_array_elements(ops) AS o(op)
    LEFT JOIN (VALUES @RISK_RULES@) AS r(prefix, risk)
      ON o.op ->> 'path' = r.prefix OR starts_with(o.op ->> 'path', r.prefix || '/')
$$
""",
    r"""
CREATE FUNCTION core.candidate_forbidden_path(arm text, ops jsonb) RETURNS text LANGUAGE sql IMMUTABLE AS $$
    SELECT o.op ->> 'path'
    FROM jsonb_array_elements(ops) AS o(op)
    WHERE NOT EXISTS (
        SELECT 1 FROM (VALUES @ALLOWED_PATHS@) AS a(arm, prefix)
        WHERE a.arm = $1 AND (o.op ->> 'path' = a.prefix OR starts_with(o.op ->> 'path', a.prefix || '/'))
    )
    LIMIT 1
$$
""",
    r"""
CREATE FUNCTION core.guard_candidate() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    ops jsonb;
    bad text;
    floor_risk text;
    rank_of jsonb := '{"low": 0, "medium": 1, "high": 2}';
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'immutable: candidates cannot be deleted' USING ERRCODE = 'EV001';
    END IF;
    IF TG_OP = 'INSERT' THEN
        IF NEW.status NOT IN ('proposed', 'awaiting_approval', 'invalid') THEN
            RAISE EXCEPTION 'a candidate starts as proposed, awaiting_approval or invalid, not %', NEW.status
                USING ERRCODE = 'EV002';
        END IF;
        IF NEW.approval_note IS NOT NULL THEN
            RAISE EXCEPTION 'a new candidate has no approval decision' USING ERRCODE = 'EV002';
        END IF;
        IF NEW.payload ->> 'candidate_id' IS DISTINCT FROM NEW.id::text
           OR NEW.payload ->> 'parent_version_hash' IS DISTINCT FROM NEW.parent_version_hash
           OR NEW.payload ->> 'child_version_hash' IS DISTINCT FROM NEW.child_version_hash
           OR NEW.payload ->> 'strategy' IS DISTINCT FROM NEW.strategy
           OR NEW.payload ->> 'risk_level' IS DISTINCT FROM NEW.risk_level
           OR NEW.payload ->> 'approval_state' IS DISTINCT FROM NEW.approval_state
           OR NEW.payload ->> 'status' IS DISTINCT FROM NEW.status
           OR NEW.payload ->> 'invalid_reason' IS DISTINCT FROM NEW.invalid_reason
           OR NEW.payload ->> 'git_commit' IS DISTINCT FROM NEW.git_commit THEN
            RAISE EXCEPTION 'candidate % payload does not match its columns', NEW.id USING ERRCODE = 'EV002';
        END IF;
        ops := NEW.payload -> 'patch' -> 'ops';
        IF jsonb_typeof(ops) IS DISTINCT FROM 'array' OR jsonb_array_length(ops) = 0 THEN
            RAISE EXCEPTION 'candidate % has no patch ops', NEW.id USING ERRCODE = 'EV002';
        END IF;
        IF NEW.status = 'invalid' THEN
            IF NEW.approval_state <> 'not_required' THEN
                RAISE EXCEPTION 'an invalid candidate is never sent for approval' USING ERRCODE = 'EV002';
            END IF;
            RETURN NEW;
        END IF;
        bad := core.candidate_forbidden_path(NEW.strategy, ops);
        IF bad IS NOT NULL THEN
            RAISE EXCEPTION 'path % is not editable by strategy %; record the candidate as invalid', bad, NEW.strategy
                USING ERRCODE = 'EV002';
        END IF;
        floor_risk := core.candidate_floor_risk(ops);
        IF (rank_of ->> NEW.risk_level)::int < (rank_of ->> floor_risk)::int THEN
            RAISE EXCEPTION 'candidate % understates its risk: % < %', NEW.id, NEW.risk_level, floor_risk
                USING ERRCODE = 'EV002';
        END IF;
        IF (NEW.risk_level = 'high') <> (NEW.approval_state = 'pending')
           OR (NEW.approval_state = 'pending') <> (NEW.status = 'awaiting_approval')
           OR NEW.approval_state NOT IN ('not_required', 'pending') THEN
            RAISE EXCEPTION 'a high-risk candidate, and only one, starts awaiting a human decision'
                USING ERRCODE = 'EV002';
        END IF;
        IF NOT EXISTS (
            SELECT 1 FROM core.agent_versions WHERE content_hash = NEW.child_version_hash AND git_commit IS NOT NULL
        ) THEN
            RAISE EXCEPTION 'child version of candidate % is not registered with its harness-store commit', NEW.id
                USING ERRCODE = 'EV002';
        END IF;
        RETURN NEW;
    END IF;
    IF (to_jsonb(NEW) - 'status' - 'approval_state' - 'approval_note')
       IS DISTINCT FROM (to_jsonb(OLD) - 'status' - 'approval_state' - 'approval_note') THEN
        RAISE EXCEPTION 'immutable: only the status and approval of candidate % can change', OLD.id
            USING ERRCODE = 'EV001';
    END IF;
    IF current_user = 'evoloop_learner' THEN
        RAISE EXCEPTION 'the learner cannot move candidates' USING ERRCODE = 'EV001';
    END IF;
    IF NEW.approval_state IS DISTINCT FROM OLD.approval_state THEN
        IF current_user IN ('evoloop_learner', 'evoloop_eval') THEN
            RAISE EXCEPTION 'approval decisions are made by a human operator, not %', current_user
                USING ERRCODE = 'EV001';
        END IF;
        IF NOT (OLD.approval_state = 'pending'
                AND ((NEW.approval_state = 'approved' AND NEW.status = 'proposed')
                     OR (NEW.approval_state = 'denied' AND NEW.status = 'rejected'))) THEN
            RAISE EXCEPTION 'approval cannot move from % to % (status %)', OLD.approval_state, NEW.approval_state,
                NEW.status USING ERRCODE = 'EV001';
        END IF;
        RETURN NEW;
    END IF;
    IF NEW.approval_note IS DISTINCT FROM OLD.approval_note THEN
        RAISE EXCEPTION 'the approval note is written with the decision only' USING ERRCODE = 'EV001';
    END IF;
    IF NEW.status = OLD.status THEN
        RETURN NEW;
    END IF;
    IF NOT ((OLD.status = 'proposed' AND NEW.status = 'screening')
            OR (OLD.status = 'screening' AND NEW.status IN ('confirming', 'rejected'))
            OR (OLD.status = 'confirming' AND NEW.status IN ('promoted', 'rejected'))) THEN
        RAISE EXCEPTION 'candidate status cannot move from % to %', OLD.status, NEW.status USING ERRCODE = 'EV001';
    END IF;
    RETURN NEW;
END $$
""",
    r"""
CREATE FUNCTION core.audit_candidate() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.approval_state IS DISTINCT FROM OLD.approval_state THEN
        INSERT INTO audit.audit_log (action, entity_type, entity_id, details)
        VALUES ('candidate.' || NEW.approval_state, 'candidate', NEW.id::text,
                jsonb_build_object('risk_level', NEW.risk_level, 'note', NEW.approval_note,
                                   'from_status', OLD.status, 'to_status', NEW.status));
    ELSIF NEW.status IS DISTINCT FROM OLD.status THEN
        INSERT INTO audit.audit_log (action, entity_type, entity_id, details)
        VALUES ('candidate.' || NEW.status, 'candidate', NEW.id::text,
                jsonb_build_object('from_status', OLD.status, 'to_status', NEW.status));
    END IF;
    RETURN NULL;
END $$
""",
    r"""
CREATE FUNCTION core.guard_lineage_candidate() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.candidate_id IS NOT NULL AND NOT EXISTS (
        SELECT 1 FROM core.candidates c
        JOIN core.agent_versions p ON p.content_hash = c.parent_version_hash
        JOIN core.agent_versions ch ON ch.content_hash = c.child_version_hash
        WHERE c.id = NEW.candidate_id AND p.id = NEW.parent_version_id AND ch.id = NEW.child_version_id
    ) THEN
        RAISE EXCEPTION 'lineage edge does not match candidate %', NEW.candidate_id USING ERRCODE = 'EV002';
    END IF;
    RETURN NEW;
END $$
""",
)

TRIGGERS = (
    "CREATE TRIGGER core_candidates_guard BEFORE INSERT OR UPDATE OR DELETE ON core.candidates"
    " FOR EACH ROW EXECUTE FUNCTION core.guard_candidate()",
    "CREATE TRIGGER core_candidates_no_truncate BEFORE TRUNCATE ON core.candidates"
    " FOR EACH STATEMENT EXECUTE FUNCTION core.reject_mutation()",
    "CREATE TRIGGER core_candidates_audit AFTER UPDATE ON core.candidates"
    " FOR EACH ROW EXECUTE FUNCTION core.audit_candidate()",
    "CREATE TRIGGER core_agent_lineage_candidate BEFORE INSERT ON core.agent_lineage"
    " FOR EACH ROW EXECUTE FUNCTION core.guard_lineage_candidate()",
)

GRANTS = (
    "GRANT SELECT, INSERT ON core.candidates TO evoloop_learner",
    "GRANT SELECT, UPDATE (status) ON core.candidates TO evoloop_eval",
)

ALTERS = (
    "ALTER TABLE core.agent_lineage ADD CONSTRAINT fk_agent_lineage_candidate"
    " FOREIGN KEY (candidate_id) REFERENCES core.candidates (id)",
)
UNALTERS = ("ALTER TABLE core.agent_lineage DROP CONSTRAINT fk_agent_lineage_candidate",)


def _sql(statement: str) -> None:
    op.get_bind().exec_driver_sql(statement.strip())


def upgrade() -> None:
    md = sa.MetaData()
    _tables(md)
    md.create_all(op.get_bind(), tables=[t for t in md.sorted_tables if t.fullname in TABLES])
    for statement in ALTERS + FUNCTIONS + TRIGGERS + GRANTS:
        _sql(statement.replace("@RISK_RULES@", _values(RISK_RULES)).replace("@ALLOWED_PATHS@", _values(ALLOWED_PATHS)))


def downgrade() -> None:
    _sql("DROP TRIGGER core_agent_lineage_candidate ON core.agent_lineage")
    for statement in UNALTERS:
        _sql(statement)
    for table in TABLES:
        _sql(f"DROP TABLE {table}")
    for name in ("guard_candidate()", "audit_candidate()", "guard_lineage_candidate()"):
        _sql(f"DROP FUNCTION core.{name}")
    _sql("DROP FUNCTION core.candidate_floor_risk(jsonb)")
    _sql("DROP FUNCTION core.candidate_forbidden_path(text, jsonb)")
