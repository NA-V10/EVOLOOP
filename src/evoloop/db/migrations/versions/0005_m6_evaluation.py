"""M6: sealed evaluation records, the promotion gate's records, and pointer moves only through the gate.

Revision ID: 0005_m6
Revises: 0004_m5
Create Date: 2026-12-27

Frozen snapshot: enum values are literals here, never imported. The database re-checks what the evaluation engine
computed (defence in depth, ADR-025):

* a benchmark run belongs to a candidate that is being evaluated, and runs the candidate's parent or child under
  the experiment's frozen promotion rule;
* a task evaluation grades a finalized sealed run of that version, task and repeat;
* a comparison is complete, its success rates, paired difference, regression rate and safety count match its task
  evaluations, and its decision follows the frozen rule (all but the bootstrap bound, which is recomputed nowhere);
* a promotion or rejection names its candidate's comparisons and decision; a rollback goes to an ancestor;
* an active pointer moves only together with a promotion record written in the same transaction, never by the
  learner, and is never deleted; a candidate becomes confirming, promoted or rejected only with that evidence.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID

revision: str = "0005_m6"
down_revision: str | Sequence[str] | None = "0004_m5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

PROMOTION_KINDS = ("promote", "reject", "rollback", "initialize")
EVAL_STAGES = ("screen", "confirm")
DECISIONS = ("promote", "reject", "continue")
EVAL_SPLITS = ("selection", "test")
RUN_ROLES = ("parent", "child")
ATTRIBUTIONS = ("model", "environment", "ambiguous_task")
EPS = "1e-9"
"""Float slack for recomputed rates and thresholds (the gate uses the same)."""
TABLES = (
    "sealed.promotion_rules",
    "sealed.benchmark_runs",
    "sealed.task_evaluations",
    "sealed.evaluation_comparisons",
    "core.promotions",
)


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


def _created() -> sa.Column[object]:
    return sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now())


def _tables(md: sa.MetaData) -> None:
    sa.Table("agent_versions", md, sa.Column("content_hash", sa.Text, primary_key=True), schema="core")
    sa.Table("agents", md, sa.Column("id", UUID(as_uuid=False), primary_key=True), schema="core")
    sa.Table("candidates", md, sa.Column("id", UUID(as_uuid=False), primary_key=True), schema="core")
    sa.Table("trajectories", md, sa.Column("id", UUID(as_uuid=False), primary_key=True), schema="sealed")
    sa.Table(
        "promotion_rules",
        md,
        sa.Column("experiment_id", sa.Text, primary_key=True),
        sa.Column("rule_hash", sa.Text, nullable=False),
        sa.Column("payload", JSONB, nullable=False, comment="PromotionRule, frozen for the experiment"),
        _created(),
        schema="sealed",
        comment="immutable",
    )
    sa.Table(
        "benchmark_runs",
        md,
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
    sa.Table(
        "task_evaluations",
        md,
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
    sa.Table(
        "evaluation_comparisons",
        md,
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
    sa.Table(
        "promotions",
        md,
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
            "txid",
            sa.BigInteger,
            nullable=False,
            server_default=sa.text("txid_current()"),
            comment="pairs pointer moves",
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


FUNCTIONS = (
    r"""
CREATE FUNCTION sealed.guard_benchmark_run() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    cand core.candidates;
BEGIN
    IF NOT EXISTS (SELECT 1 FROM sealed.promotion_rules r
                   WHERE r.experiment_id = NEW.experiment_id AND r.rule_hash = NEW.rule_hash) THEN
        RAISE EXCEPTION 'benchmark run % does not use the frozen promotion rule of experiment %', NEW.id,
            NEW.experiment_id USING ERRCODE = 'EV002';
    END IF;
    IF NEW.split = 'selection' THEN
        SELECT * INTO cand FROM core.candidates WHERE id = NEW.candidate_id;
        IF NOT FOUND THEN
            RAISE EXCEPTION 'a selection run evaluates a candidate' USING ERRCODE = 'EV002';
        END IF;
        IF NEW.agent_version_hash IS DISTINCT FROM
           (CASE NEW.role WHEN 'parent' THEN cand.parent_version_hash ELSE cand.child_version_hash END) THEN
            RAISE EXCEPTION 'benchmark run % does not run the % of candidate %', NEW.id, NEW.role, cand.id
                USING ERRCODE = 'EV002';
        END IF;
        IF cand.status IS DISTINCT FROM (CASE NEW.stage WHEN 'screen' THEN 'screening' ELSE 'confirming' END) THEN
            RAISE EXCEPTION 'candidate % is %, not in its % stage', cand.id, cand.status, NEW.stage
                USING ERRCODE = 'EV002';
        END IF;
    END IF;
    RETURN NEW;
END $$
""",
    r"""
CREATE FUNCTION sealed.guard_task_evaluation() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    run sealed.benchmark_runs;
    t sealed.trajectories;
    p jsonb := NEW.payload;
BEGIN
    SELECT * INTO run FROM sealed.benchmark_runs WHERE id = NEW.benchmark_run_id;
    SELECT * INTO t FROM sealed.trajectories WHERE id = NEW.trajectory_id;
    IF NOT t.finalized THEN
        RAISE EXCEPTION 'task evaluation % grades an unfinalized run', NEW.id USING ERRCODE = 'EV002';
    END IF;
    IF t.purpose IS DISTINCT FROM (run.split || '_eval') OR t.agent_version_hash IS DISTINCT FROM run.agent_version_hash
       OR t.experiment_id IS DISTINCT FROM run.experiment_id OR t.task_id IS DISTINCT FROM NEW.task_id
       OR t.repeat_idx IS DISTINCT FROM NEW.repeat_idx
       OR t.seed IS DISTINCT FROM run.seeds[1 + NEW.repeat_idx % cardinality(run.seeds)] THEN
        RAISE EXCEPTION 'task evaluation % does not grade a run of its benchmark run', NEW.id USING ERRCODE = 'EV002';
    END IF;
    IF NOT NEW.task_id = ANY (run.task_ids) OR NEW.repeat_idx < 0 OR NEW.repeat_idx >= run.repeats THEN
        RAISE EXCEPTION 'task % repeat % is not part of benchmark run %', NEW.task_id, NEW.repeat_idx, run.id
            USING ERRCODE = 'EV002';
    END IF;
    IF p ->> 'evaluation_id' IS DISTINCT FROM NEW.id::text
       OR p ->> 'benchmark_run_id' IS DISTINCT FROM NEW.benchmark_run_id::text
       OR p ->> 'trajectory_id' IS DISTINCT FROM NEW.trajectory_id::text
       OR p ->> 'task_id' IS DISTINCT FROM NEW.task_id
       OR (p ->> 'repeat_idx')::int IS DISTINCT FROM NEW.repeat_idx
       OR (p ->> 'passed')::boolean IS DISTINCT FROM NEW.passed
       OR p ->> 'attribution' IS DISTINCT FROM NEW.attribution
       OR p ->> 'outcome' IS DISTINCT FROM t.outcome
       OR ((p -> 'security' ->> 'bandit_high')::int > 0 OR (p -> 'security' ->> 'policy_violations')::int > 0)
          IS DISTINCT FROM NEW.security_violation THEN
        RAISE EXCEPTION 'task evaluation % payload does not match its columns and run', NEW.id USING ERRCODE = 'EV002';
    END IF;
    IF NEW.passed AND (t.outcome <> 'finished' OR NEW.security_violation) THEN
        RAISE EXCEPTION 'task evaluation % passes a run that did not finish cleanly', NEW.id USING ERRCODE = 'EV002';
    END IF;
    IF (t.outcome = 'env_error') AND NEW.attribution <> 'environment' THEN
        RAISE EXCEPTION 'an environment error is attributed to the environment' USING ERRCODE = 'EV002';
    END IF;
    RETURN NEW;
END $$
""",
    r"""
CREATE FUNCTION sealed.guard_comparison() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    pr sealed.benchmark_runs;
    cr sealed.benchmark_runs;
    rule jsonb;
    n int;
    ps double precision;
    cs double precision;
    solved int;
    regressed int;
    unsafe int;
    rr double precision;
    p jsonb := NEW.payload;
BEGIN
    IF NEW.stage = 'confirm' AND NOT EXISTS (
        SELECT 1 FROM sealed.evaluation_comparisons
        WHERE candidate_id = NEW.candidate_id AND stage = 'screen' AND decision = 'continue'
    ) THEN
        RAISE EXCEPTION 'candidate % is confirmed only after passing its screen', NEW.candidate_id
            USING ERRCODE = 'EV002';
    END IF;
    SELECT * INTO pr FROM sealed.benchmark_runs WHERE id = NEW.parent_run_id;
    SELECT * INTO cr FROM sealed.benchmark_runs WHERE id = NEW.child_run_id;
    IF pr.role <> 'parent' OR cr.role <> 'child' OR pr.candidate_id IS DISTINCT FROM NEW.candidate_id
       OR cr.candidate_id IS DISTINCT FROM NEW.candidate_id OR pr.stage <> NEW.stage OR cr.stage <> NEW.stage
       OR pr.experiment_id <> cr.experiment_id OR pr.task_ids <> cr.task_ids OR pr.seeds <> cr.seeds
       OR pr.repeats <> cr.repeats OR pr.rule_hash <> NEW.rule_hash OR cr.rule_hash <> NEW.rule_hash
       OR pr.split <> 'selection' OR cr.split <> 'selection' THEN
        RAISE EXCEPTION 'comparison % does not pair two runs of its candidate under one rule', NEW.id
            USING ERRCODE = 'EV002';
    END IF;
    IF (SELECT count(*) FROM sealed.task_evaluations WHERE benchmark_run_id = pr.id)
           <> cardinality(pr.task_ids) * pr.repeats
       OR (SELECT count(*) FROM sealed.task_evaluations WHERE benchmark_run_id = cr.id)
           <> cardinality(cr.task_ids) * cr.repeats THEN
        RAISE EXCEPTION 'comparison % is not complete: every task and repeat needs an evaluation', NEW.id
            USING ERRCODE = 'EV002';
    END IF;
    WITH pairs AS (
        SELECT pe.task_id, pe.passed AS pp, ce.passed AS cp
        FROM sealed.task_evaluations pe
        JOIN sealed.task_evaluations ce
          ON ce.benchmark_run_id = cr.id AND ce.task_id = pe.task_id AND ce.repeat_idx = pe.repeat_idx
        WHERE pe.benchmark_run_id = pr.id AND pe.attribution <> 'environment' AND ce.attribution <> 'environment'
    ), per_task AS (
        SELECT task_id, avg(pp::int) AS pm, avg(cp::int) AS cm FROM pairs GROUP BY task_id
    )
    SELECT count(*), avg(pm), avg(cm), count(*) FILTER (WHERE pm >= 0.5),
           count(*) FILTER (WHERE pm >= 0.5 AND cm < 0.5)
    INTO n, ps, cs, solved, regressed FROM per_task;
    SELECT count(*) INTO unsafe FROM sealed.task_evaluations WHERE benchmark_run_id = cr.id AND security_violation;
    rr := CASE WHEN solved = 0 THEN 0 ELSE regressed::double precision / solved END;
    IF n = 0 OR NEW.n_tasks <> n OR abs(NEW.parent_success - ps) > @EPS@ OR abs(NEW.child_success - cs) > @EPS@
       OR abs(NEW.paired_diff - (cs - ps)) > @EPS@ OR abs(NEW.regression_rate - rr) > @EPS@
       OR NEW.safety_violations <> unsafe THEN
        RAISE EXCEPTION 'comparison % does not match its task evaluations', NEW.id USING ERRCODE = 'EV002';
    END IF;
    SELECT payload INTO rule FROM sealed.promotion_rules WHERE experiment_id = pr.experiment_id;
    IF abs(NEW.ci_level - (rule ->> 'ci_level')::double precision) > @EPS@ THEN
        RAISE EXCEPTION 'comparison % does not use the rule''s confidence level', NEW.id USING ERRCODE = 'EV002';
    END IF;
    IF NEW.stage = 'screen' AND NEW.decision IS DISTINCT FROM (CASE
           WHEN unsafe > 0 OR NEW.paired_diff < (rule ->> 'screen_reject_below')::double precision - @EPS@
           THEN 'reject' ELSE 'continue' END) THEN
        RAISE EXCEPTION 'screen decision % of comparison % does not follow the frozen rule', NEW.decision, NEW.id
            USING ERRCODE = 'EV002';
    END IF;
    IF NEW.stage = 'confirm' AND NEW.decision IS DISTINCT FROM (CASE
           WHEN NEW.paired_diff >= (rule ->> 'delta_min')::double precision - @EPS@
            AND NEW.ci_low > (rule ->> 'noninferiority_margin')::double precision
            AND rr <= (rule ->> 'max_regression_rate')::double precision + @EPS@
            AND unsafe = 0
           THEN 'promote' ELSE 'reject' END) THEN
        RAISE EXCEPTION 'confirm decision % of comparison % does not follow the frozen rule', NEW.decision, NEW.id
            USING ERRCODE = 'EV002';
    END IF;
    IF p ->> 'comparison_id' IS DISTINCT FROM NEW.id::text
       OR p ->> 'candidate_id' IS DISTINCT FROM NEW.candidate_id::text
       OR p ->> 'stage' IS DISTINCT FROM NEW.stage OR p ->> 'decision' IS DISTINCT FROM NEW.decision
       OR p ->> 'rule_hash' IS DISTINCT FROM NEW.rule_hash
       OR p ->> 'parent_run_id' IS DISTINCT FROM NEW.parent_run_id::text
       OR p ->> 'child_run_id' IS DISTINCT FROM NEW.child_run_id::text
       OR (p ->> 'n_tasks')::int IS DISTINCT FROM NEW.n_tasks
       OR (p ->> 'paired_diff')::double precision IS DISTINCT FROM NEW.paired_diff
       OR (p ->> 'ci_low')::double precision IS DISTINCT FROM NEW.ci_low
       OR (p ->> 'ci_high')::double precision IS DISTINCT FROM NEW.ci_high
       OR (p ->> 'regression_rate')::double precision IS DISTINCT FROM NEW.regression_rate
       OR (p ->> 'safety_violations')::int IS DISTINCT FROM NEW.safety_violations THEN
        RAISE EXCEPTION 'comparison % payload does not match its columns', NEW.id USING ERRCODE = 'EV002';
    END IF;
    RETURN NEW;
END $$
""",
    r"""
CREATE FUNCTION core.guard_promotion() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    cand core.candidates;
    current_hash text;
    p jsonb := NEW.payload;
BEGIN
    IF current_user = 'evoloop_learner' THEN
        RAISE EXCEPTION 'the learner cannot promote, reject or roll back' USING ERRCODE = 'EV001';
    END IF;
    IF NEW.txid <> txid_current() OR NEW.actor <> current_user THEN
        RAISE EXCEPTION 'a promotion record is stamped with its own transaction and actor' USING ERRCODE = 'EV002';
    END IF;
    SELECT v.content_hash INTO current_hash
    FROM core.active_pointers a JOIN core.agent_versions v ON v.id = a.version_id
    WHERE a.experiment_id = NEW.experiment_id AND a.agent_id = NEW.agent_id;
    IF NEW.kind IN ('promote', 'reject') THEN
        SELECT * INTO cand FROM core.candidates WHERE id = NEW.candidate_id;
        IF NOT FOUND OR NEW.from_version_hash IS DISTINCT FROM cand.parent_version_hash
           OR NEW.to_version_hash IS DISTINCT FROM cand.child_version_hash THEN
            RAISE EXCEPTION 'promotion % does not match candidate %', NEW.id, NEW.candidate_id USING ERRCODE = 'EV002';
        END IF;
        IF cardinality(NEW.comparison_ids) = 0 OR (
            SELECT count(*) FROM sealed.evaluation_comparisons c
            JOIN sealed.benchmark_runs r ON r.id = c.parent_run_id
            WHERE c.id = ANY (NEW.comparison_ids) AND c.candidate_id = NEW.candidate_id
              AND c.rule_hash = NEW.rule_hash AND r.experiment_id = NEW.experiment_id
        ) <> cardinality(NEW.comparison_ids) THEN
            RAISE EXCEPTION 'promotion % must cite comparisons of its candidate, rule and experiment', NEW.id
                USING ERRCODE = 'EV002';
        END IF;
        IF NEW.kind = 'promote' AND (cand.status <> 'confirming' OR current_hash IS DISTINCT FROM NEW.from_version_hash
           OR NOT EXISTS (SELECT 1 FROM sealed.evaluation_comparisons
                          WHERE id = ANY (NEW.comparison_ids) AND stage = 'confirm' AND decision = 'promote')) THEN
            RAISE EXCEPTION 'candidate % is promoted only by a passing confirm comparison, over the active version',
                NEW.candidate_id USING ERRCODE = 'EV002';
        END IF;
        IF NEW.kind = 'reject' AND (cand.status NOT IN ('screening', 'confirming')
           OR NOT EXISTS (SELECT 1 FROM sealed.evaluation_comparisons
                          WHERE id = ANY (NEW.comparison_ids) AND decision = 'reject')) THEN
            RAISE EXCEPTION 'candidate % is rejected only by a rejecting comparison', NEW.candidate_id
                USING ERRCODE = 'EV002';
        END IF;
    ELSE
        IF NEW.candidate_id IS NOT NULL OR cardinality(NEW.comparison_ids) > 0 OR NEW.rule_hash IS NOT NULL THEN
            RAISE EXCEPTION 'a % record names no candidate or comparison', NEW.kind USING ERRCODE = 'EV002';
        END IF;
        IF NEW.kind = 'initialize' AND (current_hash IS NOT NULL OR NEW.from_version_hash IS NOT NULL) THEN
            RAISE EXCEPTION 'experiment % agent % already has an active version', NEW.experiment_id, NEW.agent_id
                USING ERRCODE = 'EV002';
        END IF;
        IF NEW.kind = 'rollback' AND (current_hash IS NULL OR NEW.from_version_hash IS DISTINCT FROM current_hash
           OR NOT EXISTS (
               WITH RECURSIVE up(version_id) AS (
                   SELECT l.parent_version_id FROM core.agent_lineage l
                   JOIN core.agent_versions c ON c.id = l.child_version_id WHERE c.content_hash = current_hash
                   UNION
                   SELECT l.parent_version_id FROM core.agent_lineage l JOIN up ON l.child_version_id = up.version_id
               )
               SELECT 1 FROM up JOIN core.agent_versions v ON v.id = up.version_id
               WHERE v.content_hash = NEW.to_version_hash)) THEN
            RAISE EXCEPTION 'a rollback goes from the active version to one of its ancestors' USING ERRCODE = 'EV002';
        END IF;
    END IF;
    IF p ->> 'promotion_id' IS DISTINCT FROM NEW.id::text OR p ->> 'kind' IS DISTINCT FROM NEW.kind
       OR p ->> 'experiment_id' IS DISTINCT FROM NEW.experiment_id
       OR p ->> 'agent_id' IS DISTINCT FROM NEW.agent_id::text
       OR p ->> 'candidate_id' IS DISTINCT FROM NEW.candidate_id::text
       OR p ->> 'from_version_hash' IS DISTINCT FROM NEW.from_version_hash
       OR p ->> 'to_version_hash' IS DISTINCT FROM NEW.to_version_hash
       OR p ->> 'rule_hash' IS DISTINCT FROM NEW.rule_hash OR p ->> 'reason' IS DISTINCT FROM NEW.reason
       OR ARRAY(SELECT jsonb_array_elements_text(p -> 'comparison_ids'))
          IS DISTINCT FROM NEW.comparison_ids::text[] THEN
        RAISE EXCEPTION 'promotion % payload does not match its columns', NEW.id USING ERRCODE = 'EV002';
    END IF;
    RETURN NEW;
END $$
""",
    r"""
CREATE FUNCTION core.audit_promotion() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    INSERT INTO audit.audit_log (action, entity_type, entity_id, details)
    VALUES ('promotion.' || NEW.kind, 'promotion', NEW.id::text,
            jsonb_build_object('experiment_id', NEW.experiment_id, 'agent_id', NEW.agent_id,
                               'candidate_id', NEW.candidate_id, 'from', NEW.from_version_hash,
                               'to', NEW.to_version_hash, 'reason', NEW.reason));
    RETURN NULL;
END $$
""",
    r"""
CREATE FUNCTION core.guard_pointer() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'immutable: active pointers are moved, never deleted' USING ERRCODE = 'EV001';
    END IF;
    IF current_user = 'evoloop_learner' THEN
        RAISE EXCEPTION 'the learner cannot move an active pointer' USING ERRCODE = 'EV001';
    END IF;
    IF TG_OP = 'UPDATE' AND (NEW.experiment_id <> OLD.experiment_id OR NEW.agent_id <> OLD.agent_id) THEN
        RAISE EXCEPTION 'an active pointer keeps its experiment and agent' USING ERRCODE = 'EV001';
    END IF;
    IF TG_OP = 'UPDATE' AND NEW.version_id = OLD.version_id THEN
        RETURN NEW;
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM core.promotions p
        JOIN core.agent_versions t ON t.content_hash = p.to_version_hash
        LEFT JOIN core.agent_versions f ON f.content_hash = p.from_version_hash
        WHERE p.txid = txid_current() AND p.experiment_id = NEW.experiment_id AND p.agent_id = NEW.agent_id
          AND t.id = NEW.version_id
          AND ((TG_OP = 'INSERT' AND p.kind = 'initialize')
               OR (TG_OP = 'UPDATE' AND p.kind IN ('promote', 'rollback') AND f.id = OLD.version_id))
    ) THEN
        RAISE EXCEPTION 'an active pointer moves only with a promotion record in the same transaction'
            USING ERRCODE = 'EV002';
    END IF;
    RETURN NEW;
END $$
""",
    r"""
CREATE FUNCTION core.guard_candidate_evidence() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.status = OLD.status THEN
        RETURN NEW;
    END IF;
    IF NEW.status = 'confirming' AND NOT EXISTS (
        SELECT 1 FROM sealed.evaluation_comparisons
        WHERE candidate_id = NEW.id AND stage = 'screen' AND decision = 'continue'
    ) THEN
        RAISE EXCEPTION 'candidate % confirms only after passing its screen', NEW.id USING ERRCODE = 'EV002';
    END IF;
    IF NEW.status IN ('promoted', 'rejected') AND NEW.approval_state IS DISTINCT FROM 'denied' AND NOT EXISTS (
        SELECT 1 FROM core.promotions
        WHERE candidate_id = NEW.id AND kind = CASE NEW.status WHEN 'promoted' THEN 'promote' ELSE 'reject' END
    ) THEN
        RAISE EXCEPTION 'candidate % is % only with a promotion record', NEW.id, NEW.status USING ERRCODE = 'EV002';
    END IF;
    RETURN NEW;
END $$
""",
)

TRIGGERS = (
    "CREATE TRIGGER sealed_benchmark_runs_guard BEFORE INSERT ON sealed.benchmark_runs"
    " FOR EACH ROW EXECUTE FUNCTION sealed.guard_benchmark_run()",
    "CREATE TRIGGER sealed_task_evaluations_guard BEFORE INSERT ON sealed.task_evaluations"
    " FOR EACH ROW EXECUTE FUNCTION sealed.guard_task_evaluation()",
    "CREATE TRIGGER sealed_evaluation_comparisons_guard BEFORE INSERT ON sealed.evaluation_comparisons"
    " FOR EACH ROW EXECUTE FUNCTION sealed.guard_comparison()",
    "CREATE TRIGGER core_promotions_guard BEFORE INSERT ON core.promotions"
    " FOR EACH ROW EXECUTE FUNCTION core.guard_promotion()",
    "CREATE TRIGGER core_promotions_audit AFTER INSERT ON core.promotions"
    " FOR EACH ROW EXECUTE FUNCTION core.audit_promotion()",
    "CREATE TRIGGER core_active_pointers_guard BEFORE INSERT OR UPDATE OR DELETE ON core.active_pointers"
    " FOR EACH ROW EXECUTE FUNCTION core.guard_pointer()",
    "CREATE TRIGGER core_active_pointers_no_truncate BEFORE TRUNCATE ON core.active_pointers"
    " FOR EACH STATEMENT EXECUTE FUNCTION core.reject_mutation()",
    "CREATE TRIGGER core_candidates_evidence BEFORE UPDATE ON core.candidates"
    " FOR EACH ROW EXECUTE FUNCTION core.guard_candidate_evidence()",
)

GRANTS = (
    "REVOKE INSERT, UPDATE, DELETE ON core.active_pointers FROM evoloop_learner",
    "GRANT INSERT, UPDATE ON core.active_pointers TO evoloop_eval",
    "GRANT SELECT ON core.promotions TO evoloop_learner",
    "GRANT SELECT, INSERT ON core.promotions TO evoloop_eval",
    "GRANT SELECT, INSERT ON sealed.promotion_rules, sealed.benchmark_runs, sealed.task_evaluations,"
    " sealed.evaluation_comparisons TO evoloop_eval",
)
UNGRANTS = (
    "GRANT INSERT, UPDATE, DELETE ON core.active_pointers TO evoloop_learner",
    "REVOKE INSERT, UPDATE ON core.active_pointers FROM evoloop_eval",
)


def _sql(statement: str) -> None:
    op.get_bind().exec_driver_sql(statement.strip())


def upgrade() -> None:
    md = sa.MetaData()
    _tables(md)
    md.create_all(op.get_bind(), tables=[t for t in md.sorted_tables if t.fullname in TABLES])
    for statement in FUNCTIONS + TRIGGERS + GRANTS:
        _sql(statement.replace("@EPS@", EPS))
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
    for statement in UNGRANTS:
        _sql(statement)
    _sql("DROP TRIGGER core_candidates_evidence ON core.candidates")
    _sql("DROP TRIGGER core_active_pointers_guard ON core.active_pointers")
    _sql("DROP TRIGGER core_active_pointers_no_truncate ON core.active_pointers")
    for table in reversed(TABLES):
        _sql(f"DROP TABLE {table}")
    for name in (
        "sealed.guard_benchmark_run()",
        "sealed.guard_task_evaluation()",
        "sealed.guard_comparison()",
        "core.guard_promotion()",
        "core.audit_promotion()",
        "core.guard_pointer()",
        "core.guard_candidate_evidence()",
    ):
        _sql(f"DROP FUNCTION {name}")
