"""M3: experiences, clusters, memory items, provenance, snapshots and retrieval logs.

Revision ID: 0002_m3
Revises: 0001_m2
Create Date: 2026-12-26

Frozen snapshot: enum values are literals here, never imported.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID

revision: str = "0002_m3"
down_revision: str | Sequence[str] | None = "0001_m2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

KINDS = ("failure", "success", "inefficiency")
ATTRIBUTIONS = ("model", "environment", "ambiguous_task")
CATEGORIES = (
    "planning",
    "repo_understanding",
    "context_retrieval",
    "tool_selection",
    "incorrect_modification",
    "test_interpretation",
    "recovery",
    "inefficient_workflow",
    "other",
)
HYPOTHESIS = ("hypothesis", "supported", "refuted")
ANALYZERS = ("deterministic", "llm", "hybrid")
MEMORY_TYPES = ("episodic", "semantic", "procedural", "improvement")
MEMORY_STATUSES = ("active", "superseded", "expired", "deprecated")
SOURCES = ("trajectory", "experience", "cluster", "knowledge", "skill", "candidate", "improvement_episode")
RELATIONS = ("derived_from", "supports", "contradicts")
LEARNING_PURPOSES = ("train", "skill_trial")
IMMUTABLE = (
    "core.experience_clusters",
    "core.cluster_members",
    "core.provenance_links",
    "core.memory_snapshots",
    "core.memory_snapshot_items",
    "core.retrieval_logs",
)
TABLES = (
    "core.retrieval_logs",
    "core.memory_snapshot_items",
    "core.memory_snapshots",
    "core.provenance_links",
    "core.memory_items",
    "core.cluster_members",
    "core.experience_clusters",
    "core.experiences",
)


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


def _created() -> sa.Column[object]:
    return sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now())


def _tables(md: sa.MetaData) -> None:
    # Referenced tables from 0001, declared minimally so the foreign keys resolve.
    sa.Table("trajectories", md, sa.Column("id", UUID(as_uuid=False), primary_key=True), schema="core")
    sa.Table("model_configs", md, sa.Column("content_hash", sa.Text, primary_key=True), schema="core")
    sa.Table(
        "experiences",
        md,
        sa.Column("id", UUID(as_uuid=False), primary_key=True),
        sa.Column("trajectory_id", UUID(as_uuid=False), sa.ForeignKey("core.trajectories.id"), nullable=False),
        sa.Column("kind", sa.Text, nullable=False),
        sa.Column("category", sa.Text, nullable=True),
        sa.Column("attribution", sa.Text, nullable=False),
        sa.Column("signal", sa.Text, nullable=True, comment="deterministic extractor id; NULL for the LLM classifier"),
        sa.Column("analyzer", sa.Text, nullable=False),
        sa.Column(
            "analyzer_model_config_hash", sa.Text, sa.ForeignKey("core.model_configs.content_hash"), nullable=True
        ),
        sa.Column("confidence", sa.Float, nullable=False),
        sa.Column("status", sa.Text, nullable=False, server_default="hypothesis"),
        sa.Column("payload", JSONB, nullable=False, comment="Experience"),
        _created(),
        sa.CheckConstraint(_in("kind", KINDS), name="ck_experiences_kind"),
        sa.CheckConstraint("category IS NULL OR " + _in("category", CATEGORIES), name="ck_experiences_category"),
        sa.CheckConstraint(_in("attribution", ATTRIBUTIONS), name="ck_experiences_attribution"),
        sa.CheckConstraint(_in("analyzer", ANALYZERS), name="ck_experiences_analyzer"),
        sa.CheckConstraint(_in("status", HYPOTHESIS), name="ck_experiences_status"),
        sa.CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_experiences_confidence"),
        sa.Index("ix_experiences_trajectory", "trajectory_id"),
        sa.Index("ix_experiences_category", "category"),
        schema="core",
        comment="immutable except status, which only the eval role may change",
    )
    sa.Table(
        "experience_clusters",
        md,
        sa.Column("id", UUID(as_uuid=False), primary_key=True),
        sa.Column("category", sa.Text, nullable=False),
        sa.Column("embedder", sa.Text, nullable=False),
        sa.Column("centroid", ARRAY(sa.Float), nullable=False, comment="embedding of the founding experience"),
        _created(),
        sa.CheckConstraint(_in("category", CATEGORIES), name="ck_experience_clusters_category"),
        schema="core",
        comment="immutable",
    )
    sa.Table(
        "cluster_members",
        md,
        sa.Column("experience_id", UUID(as_uuid=False), sa.ForeignKey("core.experiences.id"), primary_key=True),
        sa.Column("cluster_id", UUID(as_uuid=False), sa.ForeignKey("core.experience_clusters.id"), nullable=False),
        sa.Column("similarity", sa.Float, nullable=False),
        _created(),
        sa.Index("ix_cluster_members_cluster", "cluster_id"),
        schema="core",
        comment="immutable; an experience joins at most one cluster",
    )
    sa.Table(
        "memory_items",
        md,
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
        sa.UniqueConstraint("lineage_id", "version", name="uq_memory_items_lineage_version"),
        sa.CheckConstraint(_in("memory_type", MEMORY_TYPES), name="ck_memory_items_type"),
        sa.CheckConstraint(_in("status", MEMORY_STATUSES), name="ck_memory_items_status"),
        sa.CheckConstraint("version >= 1", name="ck_memory_items_version"),
        sa.CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_memory_items_confidence"),
        sa.CheckConstraint("valid_to IS NULL OR valid_to > valid_from", name="ck_memory_items_validity"),
        sa.Index("ix_memory_items_type_status", "memory_type", "status"),
        sa.Index("ix_memory_items_content", "memory_type", "content_hash"),
        schema="core",
        comment="immutable except status and valid_to (active -> superseded/expired/deprecated, audited)",
    )
    sa.Table(
        "provenance_links",
        md,
        sa.Column("item_id", UUID(as_uuid=False), sa.ForeignKey("core.memory_items.id"), primary_key=True),
        sa.Column("source_type", sa.Text, primary_key=True),
        sa.Column("source_id", sa.Text, primary_key=True),
        sa.Column("relation", sa.Text, primary_key=True),
        _created(),
        sa.CheckConstraint(_in("source_type", SOURCES), name="ck_provenance_links_source"),
        sa.CheckConstraint(_in("relation", RELATIONS), name="ck_provenance_links_relation"),
        schema="core",
        comment="immutable",
    )
    sa.Table(
        "memory_snapshots",
        md,
        sa.Column("id", UUID(as_uuid=False), primary_key=True),
        sa.Column("items_hash", sa.Text, nullable=False),
        sa.Column("item_count", sa.Integer, nullable=False),
        _created(),
        schema="core",
        comment="immutable: exactly which item versions a run could see",
    )
    sa.Table(
        "memory_snapshot_items",
        md,
        sa.Column("snapshot_id", UUID(as_uuid=False), sa.ForeignKey("core.memory_snapshots.id"), primary_key=True),
        sa.Column("item_id", UUID(as_uuid=False), sa.ForeignKey("core.memory_items.id"), primary_key=True),
        schema="core",
        comment="immutable",
    )
    sa.Table(
        "retrieval_logs",
        md,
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


FUNCTIONS = (
    r"""
CREATE FUNCTION core.guard_experience() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    t_purpose text;
    t_final boolean;
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'immutable: experiences cannot be deleted' USING ERRCODE = 'EV001';
    END IF;
    IF TG_OP = 'INSERT' THEN
        SELECT purpose, finalized INTO t_purpose, t_final FROM core.trajectories WHERE id = NEW.trajectory_id;
        IF t_purpose IS NULL THEN
            RAISE EXCEPTION 'unknown trajectory %', NEW.trajectory_id USING ERRCODE = 'EV002';
        END IF;
        IF t_purpose NOT IN ('train', 'skill_trial') THEN
            RAISE EXCEPTION 'experiences come only from train or skill_trial runs, not %', t_purpose
                USING ERRCODE = 'EV002';
        END IF;
        IF NOT t_final THEN
            RAISE EXCEPTION 'trajectory % is not finalized', NEW.trajectory_id USING ERRCODE = 'EV002';
        END IF;
        IF NEW.status <> 'hypothesis' THEN
            RAISE EXCEPTION 'a new experience is a hypothesis' USING ERRCODE = 'EV002';
        END IF;
        RETURN NEW;
    END IF;
    IF (to_jsonb(NEW) - 'status') IS DISTINCT FROM (to_jsonb(OLD) - 'status') THEN
        RAISE EXCEPTION 'immutable: only the status of experience % can change', OLD.id USING ERRCODE = 'EV001';
    END IF;
    IF OLD.status <> 'hypothesis' OR NEW.status NOT IN ('supported', 'refuted') THEN
        RAISE EXCEPTION 'experience status moves only from hypothesis to supported or refuted'
            USING ERRCODE = 'EV001';
    END IF;
    RETURN NEW;
END $$
""",
    r"""
CREATE FUNCTION core.guard_memory_item() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    prev core.memory_items;
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'immutable: memory items cannot be deleted' USING ERRCODE = 'EV001';
    END IF;
    IF TG_OP = 'INSERT' THEN
        IF NEW.status <> 'active' THEN
            RAISE EXCEPTION 'a new memory item is active' USING ERRCODE = 'EV002';
        END IF;
        IF NEW.supersedes IS NULL THEN
            IF NEW.version <> 1 THEN
                RAISE EXCEPTION 'version % of lineage % must supersede version %', NEW.version, NEW.lineage_id,
                    NEW.version - 1 USING ERRCODE = 'EV002';
            END IF;
        ELSE
            SELECT * INTO prev FROM core.memory_items WHERE id = NEW.supersedes;
            IF prev.lineage_id IS DISTINCT FROM NEW.lineage_id OR prev.version <> NEW.version - 1
               OR prev.memory_type <> NEW.memory_type THEN
                RAISE EXCEPTION 'item % must supersede the previous version of the same lineage and type', NEW.id
                    USING ERRCODE = 'EV002';
            END IF;
        END IF;
        RETURN NEW;
    END IF;
    IF (to_jsonb(NEW) - 'status' - 'valid_to') IS DISTINCT FROM (to_jsonb(OLD) - 'status' - 'valid_to') THEN
        RAISE EXCEPTION 'immutable: only status and valid_to of memory item % can change', OLD.id
            USING ERRCODE = 'EV001';
    END IF;
    IF OLD.status <> 'active' THEN
        RAISE EXCEPTION 'immutable: memory item % is %', OLD.id, OLD.status USING ERRCODE = 'EV001';
    END IF;
    RETURN NEW;
END $$
""",
    r"""
CREATE FUNCTION core.audit_memory_item() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.status IS DISTINCT FROM OLD.status OR NEW.valid_to IS DISTINCT FROM OLD.valid_to THEN
        INSERT INTO audit.audit_log (action, entity_type, entity_id, details)
        VALUES ('memory_item.' || NEW.status, 'memory_item', NEW.id::text,
                jsonb_build_object('from_status', OLD.status, 'to_status', NEW.status, 'valid_to', NEW.valid_to));
    END IF;
    RETURN NULL;
END $$
""",
    r"""
CREATE FUNCTION core.require_provenance() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM core.provenance_links WHERE item_id = NEW.id) THEN
        RAISE EXCEPTION 'memory item % has no provenance', NEW.id USING ERRCODE = 'EV002';
    END IF;
    RETURN NULL;
END $$
""",
    r"""
CREATE FUNCTION core.guard_provenance() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    found boolean := true;
BEGIN
    IF NEW.source_type = 'trajectory' THEN
        -- only finalized train or skill_trial runs can back memory (pilot runs are never learned from: ADR-017)
        found := EXISTS (SELECT 1 FROM core.trajectories WHERE id::text = NEW.source_id
                         AND finalized AND purpose IN ('train', 'skill_trial'));
    ELSIF NEW.source_type = 'experience' THEN
        found := EXISTS (SELECT 1 FROM core.experiences WHERE id::text = NEW.source_id);
    ELSIF NEW.source_type = 'cluster' THEN
        found := EXISTS (SELECT 1 FROM core.experience_clusters WHERE id::text = NEW.source_id);
    ELSIF NEW.source_type = 'knowledge' THEN
        found := EXISTS (SELECT 1 FROM core.memory_items WHERE id::text = NEW.source_id);
    END IF;
    IF NOT found THEN
        RAISE EXCEPTION 'provenance source % % does not exist or cannot back memory', NEW.source_type, NEW.source_id
            USING ERRCODE = 'EV002';
    END IF;
    RETURN NEW;
END $$
""",
    r"""
CREATE FUNCTION core.guard_retrieval_log() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    missing uuid;
BEGIN
    SELECT i INTO missing FROM unnest(NEW.item_ids) AS i
    WHERE NOT EXISTS (SELECT 1 FROM core.memory_items m WHERE m.id = i) LIMIT 1;
    IF missing IS NOT NULL THEN
        RAISE EXCEPTION 'retrieval % returned unknown memory item %', NEW.id, missing USING ERRCODE = 'EV002';
    END IF;
    RETURN NEW;
END $$
""",
)

TRIGGERS = (
    "CREATE TRIGGER core_experiences_guard BEFORE INSERT OR UPDATE OR DELETE ON core.experiences"
    " FOR EACH ROW EXECUTE FUNCTION core.guard_experience()",
    "CREATE TRIGGER core_experiences_no_truncate BEFORE TRUNCATE ON core.experiences"
    " FOR EACH STATEMENT EXECUTE FUNCTION core.reject_mutation()",
    "CREATE TRIGGER core_memory_items_guard BEFORE INSERT OR UPDATE OR DELETE ON core.memory_items"
    " FOR EACH ROW EXECUTE FUNCTION core.guard_memory_item()",
    "CREATE TRIGGER core_memory_items_no_truncate BEFORE TRUNCATE ON core.memory_items"
    " FOR EACH STATEMENT EXECUTE FUNCTION core.reject_mutation()",
    "CREATE TRIGGER core_memory_items_audit AFTER UPDATE ON core.memory_items"
    " FOR EACH ROW EXECUTE FUNCTION core.audit_memory_item()",
    "CREATE CONSTRAINT TRIGGER core_memory_items_provenance AFTER INSERT ON core.memory_items"
    " DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION core.require_provenance()",
    "CREATE TRIGGER core_provenance_links_guard BEFORE INSERT ON core.provenance_links"
    " FOR EACH ROW EXECUTE FUNCTION core.guard_provenance()",
    "CREATE TRIGGER core_retrieval_logs_guard BEFORE INSERT ON core.retrieval_logs"
    " FOR EACH ROW EXECUTE FUNCTION core.guard_retrieval_log()",
)

GRANTS = (
    "GRANT SELECT, INSERT ON " + ", ".join(TABLES) + " TO evoloop_learner",
    "GRANT UPDATE (status, valid_to) ON core.memory_items TO evoloop_learner",
    "GRANT SELECT ON " + ", ".join(TABLES) + " TO evoloop_eval",
    "GRANT UPDATE (status) ON core.experiences TO evoloop_eval",
)


def _sql(statement: str) -> None:
    op.get_bind().exec_driver_sql(statement.strip())


def upgrade() -> None:
    md = sa.MetaData()
    _tables(md)
    new = [t for t in md.sorted_tables if t.fullname in TABLES]
    md.create_all(op.get_bind(), tables=new)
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
    for table in TABLES:
        _sql(f"DROP TABLE {table}")
    for name in (
        "guard_experience",
        "guard_memory_item",
        "audit_memory_item",
        "require_provenance",
        "guard_provenance",
        "guard_retrieval_log",
    ):
        _sql(f"DROP FUNCTION core.{name}()")
