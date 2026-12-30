"""M8: experiments, their step journal and test-checkpoint results; skill snapshots move the active pointer.

Revision ID: 0007_m8
Revises: 0006_m7
Create Date: 2026-12-30

Frozen snapshot. What the database enforces (ADR-027):

* an experiment is registered before anything runs and never changes; a journal step is written once, in order, and
  nothing is written after the experiment's ``completed`` step;
* a checkpoint result covers a planned checkpoint, and every evaluation in it cites a finalized ``test_eval`` run of
  that experiment, version and task (each run once); a reused checkpoint repeats an earlier one exactly;
* everything here is sealed: the learner has no access to schedules, results or the journal;
* an active pointer may move to the same harness with a new, non-empty snapshot of the experiment's validated skills
  (promotion kind ``skills``), and a candidate can no longer edit the snapshot itself.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision: str = "0007_m8"
down_revision: str | Sequence[str] | None = "0006_m7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TABLES = ("sealed.experiments", "sealed.experiment_steps", "sealed.experiment_results")
KINDS = "'promote', 'reject', 'rollback', 'initialize'"


def _created() -> sa.Column[object]:
    return sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()"))


def _tables(md: sa.MetaData) -> None:
    sa.Table("agent_versions", md, sa.Column("content_hash", sa.Text, primary_key=True), schema="core")
    sa.Table(
        "experiments",
        md,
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
    sa.Table(
        "experiment_steps",
        md,
        sa.Column("experiment_id", sa.Text, sa.ForeignKey("sealed.experiments.id"), primary_key=True),
        sa.Column("key", sa.Text, primary_key=True),
        sa.Column("seq", sa.Integer, nullable=False),
        sa.Column("payload", JSONB, nullable=False, comment="what the step returned"),
        _created(),
        sa.UniqueConstraint("experiment_id", "seq", name="uq_experiment_steps_seq"),
        schema="sealed",
        comment="immutable journal: a finished step is never repeated when an experiment resumes",
    )
    sa.Table(
        "experiment_results",
        md,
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


FUNCTIONS = (
    r"""
CREATE FUNCTION sealed.guard_experiment() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.config ->> 'name' IS DISTINCT FROM NEW.name OR (NEW.config ->> 'seed')::bigint IS DISTINCT FROM NEW.seed
       OR NOT EXISTS (
        SELECT 1 FROM jsonb_array_elements(NEW.plan -> 'runs') AS r(run)
        WHERE run ->> 'name' = NEW.name AND run ->> 'arm' = NEW.arm AND (run ->> 'seed')::bigint = NEW.seed
          AND run ->> 'config_hash' = NEW.config_hash
    ) THEN
        RAISE EXCEPTION 'experiment % is not a run of its study plan', NEW.id USING ERRCODE = 'EV002';
    END IF;
    RETURN NEW;
END $$
""",
    r"""
CREATE FUNCTION sealed.guard_experiment_step() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    PERFORM pg_advisory_xact_lock(hashtextextended('steps:' || NEW.experiment_id, 0));
    IF EXISTS (SELECT 1 FROM sealed.experiment_steps
               WHERE experiment_id = NEW.experiment_id AND key = 'completed') THEN
        RAISE EXCEPTION 'experiment % is completed', NEW.experiment_id USING ERRCODE = 'EV002';
    END IF;
    IF NEW.seq <> (SELECT count(*) + 1 FROM sealed.experiment_steps WHERE experiment_id = NEW.experiment_id) THEN
        RAISE EXCEPTION 'step % of experiment % is out of order', NEW.seq, NEW.experiment_id
            USING ERRCODE = 'EV002';
    END IF;
    RETURN NEW;
END $$
""",
    r"""
CREATE FUNCTION sealed.guard_experiment_result() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    p jsonb := NEW.payload;
    old sealed.experiment_results;
    n int;
    valid int;
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM sealed.experiments e
        WHERE e.id = NEW.experiment_id AND e.config -> 'schedule' -> 'test_checkpoints' @> to_jsonb(NEW.generation)
    ) THEN
        RAISE EXCEPTION 'generation % is not a planned checkpoint', NEW.generation USING ERRCODE = 'EV002';
    END IF;
    IF p ->> 'result_id' IS DISTINCT FROM NEW.id::text OR p ->> 'experiment_id' IS DISTINCT FROM NEW.experiment_id
       OR (p ->> 'generation')::int IS DISTINCT FROM NEW.generation
       OR p ->> 'agent_version_hash' IS DISTINCT FROM NEW.agent_version_hash
       OR (p ->> 'reused_from')::int IS DISTINCT FROM NEW.reused_from THEN
        RAISE EXCEPTION 'result % payload does not match its columns', NEW.id USING ERRCODE = 'EV002';
    END IF;
    IF NEW.reused_from IS NOT NULL THEN
        SELECT * INTO old FROM sealed.experiment_results
        WHERE experiment_id = NEW.experiment_id AND generation = NEW.reused_from AND generation < NEW.generation;
        IF old.id IS NULL OR old.agent_version_hash <> NEW.agent_version_hash
           OR old.payload -> 'evaluations' <> p -> 'evaluations'
           OR old.payload -> 'memory_snapshot_id' <> p -> 'memory_snapshot_id'
           OR old.payload -> 'skill_snapshot_id' <> p -> 'skill_snapshot_id' THEN
            RAISE EXCEPTION 'result % does not repeat the checkpoint it reuses', NEW.id USING ERRCODE = 'EV002';
        END IF;
        RETURN NEW;
    END IF;
    SELECT count(*), count(DISTINCT t.id) FILTER (
        WHERE t.finalized AND t.purpose = 'test_eval' AND t.experiment_id = NEW.experiment_id
          AND t.agent_version_hash = NEW.agent_version_hash AND t.task_id = e.ev ->> 'task_id'
          AND t.memory_snapshot_id::text IS NOT DISTINCT FROM (p ->> 'memory_snapshot_id')
          AND t.outcome = e.ev ->> 'outcome'
    ) INTO n, valid
    FROM jsonb_array_elements(p -> 'evaluations') AS e(ev)
    LEFT JOIN sealed.trajectories t ON t.id::text = e.ev ->> 'trajectory_id';
    IF n = 0 OR valid <> n THEN
        RAISE EXCEPTION 'result % cites runs that are not finalized test runs of its agent', NEW.id
            USING ERRCODE = 'EV002';
    END IF;
    RETURN NEW;
END $$
""",
    r"""
CREATE FUNCTION core.only_skills_change(old_hash text, new_hash text, experiment text) RETURNS boolean
LANGUAGE sql STABLE AS $$
    SELECT EXISTS (
        SELECT 1 FROM core.agent_versions o, core.agent_versions n
        WHERE o.content_hash = old_hash AND n.content_hash = new_hash
          AND (o.harness_bundle - 'skills') #- '{tools,enabled}' = (n.harness_bundle - 'skills') #- '{tools,enabled}'
          AND (o.harness_bundle #> '{tools,enabled}') - 'invoke_skill'
              = (n.harness_bundle #> '{tools,enabled}') - 'invoke_skill'
          AND (n.harness_bundle #> '{tools,enabled}') ? 'invoke_skill'
          AND EXISTS (SELECT 1 FROM core.skill_snapshot_items i
                      WHERE i.snapshot_id::text = n.harness_bundle #>> '{skills,snapshot_id}')
          AND NOT EXISTS (SELECT 1 FROM core.skill_snapshot_items i JOIN core.skills s ON s.id = i.skill_id
                          WHERE i.snapshot_id::text = n.harness_bundle #>> '{skills,snapshot_id}'
                            AND (s.scope IS DISTINCT FROM experiment OR s.status <> 'validated'))
    )
$$
""",
)

TRIGGERS = (
    "CREATE TRIGGER sealed_experiments_guard BEFORE INSERT ON sealed.experiments"
    " FOR EACH ROW EXECUTE FUNCTION sealed.guard_experiment()",
    "CREATE TRIGGER sealed_experiment_steps_guard BEFORE INSERT ON sealed.experiment_steps"
    " FOR EACH ROW EXECUTE FUNCTION sealed.guard_experiment_step()",
    "CREATE TRIGGER sealed_experiment_results_guard BEFORE INSERT ON sealed.experiment_results"
    " FOR EACH ROW EXECUTE FUNCTION sealed.guard_experiment_result()",
)
GRANTS = (
    "GRANT SELECT, INSERT ON sealed.experiments, sealed.experiment_steps, sealed.experiment_results TO evoloop_eval",
)

# Edits to functions of earlier (frozen) migrations: (function, old text, new text). Each old text occurs once.
EDITS = (
    (
        "core.guard_promotion()",
        "        IF NEW.kind = 'rollback' AND (current_hash IS NULL",
        "        IF NEW.kind = 'skills' AND (current_hash IS NULL\n"
        "           OR NEW.from_version_hash IS DISTINCT FROM current_hash\n"
        "           OR core.only_skills_change(current_hash, NEW.to_version_hash, NEW.experiment_id)\n"
        "              IS NOT TRUE) THEN\n"
        "            RAISE EXCEPTION 'only a new snapshot of the experiment''s validated skills changes without a"
        " candidate'\n"
        "                USING ERRCODE = 'EV002';\n"
        "        END IF;\n"
        "        IF NEW.kind = 'rollback' AND (current_hash IS NULL",
    ),
    ("core.guard_pointer()", "p.kind IN ('promote', 'rollback')", "p.kind IN ('promote', 'rollback', 'skills')"),
    (
        "core.candidate_forbidden_path(text, jsonb)",
        "('skill_extraction', '/skills'), ",
        "",
    ),
)


def _sql(statement: str) -> None:
    op.get_bind().exec_driver_sql(statement.strip())


def _edit(function: str, old: str, new: str) -> None:
    source = str(op.get_bind().exec_driver_sql(f"SELECT pg_get_functiondef('{function}'::regprocedure)").scalar_one())
    if source.count(old) != 1:
        raise RuntimeError(f"{function} is not the version this migration expects")
    op.get_bind().exec_driver_sql(source.replace(old, new))


def _kinds(values: str) -> None:
    _sql("ALTER TABLE core.promotions DROP CONSTRAINT ck_promotions_kind")
    _sql(f"ALTER TABLE core.promotions ADD CONSTRAINT ck_promotions_kind CHECK (kind IN ({values}))")


def upgrade() -> None:
    md = sa.MetaData()
    _tables(md)
    md.create_all(op.get_bind(), tables=[t for t in md.sorted_tables if t.fullname in TABLES])
    for statement in (*FUNCTIONS, *TRIGGERS, *GRANTS):
        _sql(statement)
    _kinds(KINDS + ", 'skills'")
    for function, old, new in EDITS:
        _edit(function, old, new)
    for table in TABLES:
        name = table.replace(".", "_")
        _sql(
            f"CREATE TRIGGER {name}_immutable BEFORE UPDATE OR DELETE ON {table}"
            " FOR EACH ROW EXECUTE FUNCTION core.reject_mutation()"
        )
        _sql(
            f"CREATE TRIGGER {name}_no_truncate BEFORE TRUNCATE ON {table}"
            " FOR EACH STATEMENT EXECUTE FUNCTION core.reject_mutation()"
        )


def downgrade() -> None:
    # refuses (check constraint) while any 'skills' record exists: such a record cannot be expressed before M8
    _kinds(KINDS)
    for function, old, new in EDITS:
        if new:
            _edit(function, new, old)
        else:
            _edit(function, "(VALUES ", "(VALUES " + old)
    for table in reversed(TABLES):
        _sql(f"DROP TABLE {table}")
    for name in ("sealed.guard_experiment()", "sealed.guard_experiment_step()", "sealed.guard_experiment_result()"):
        _sql(f"DROP FUNCTION {name}")
    _sql("DROP FUNCTION core.only_skills_change(text, text, text)")
