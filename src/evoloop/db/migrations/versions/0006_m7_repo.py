"""M7: learning-policy versions, strategy choices, verified rewards, and the improvement-episode view.

Revision ID: 0006_m7
Revises: 0005_m6
Create Date: 2026-12-30

Frozen snapshot: enum values are literals here, never imported. What the database enforces (ADR-026):

* a learning policy is an append-only chain per family (experiment): the latest version is the current policy. An
  update applies one verified reward of that experiment, once; a rollback restores an earlier version's exact state
  hash and is refused to the learner; the selector, features and seed never change;
* a strategy choice is made by the current policy, one per generation;
* a candidate made for a choice uses that choice's arm and experiment, states its measured generation cost, and
  cannot be added or evaluated once the choice's reward is issued;
* a verified reward is written only by the evaluation plane, covers every comparison of the choice's candidates, and
  its components, value and cost are recomputed here from the sealed comparisons.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID

revision: str = "0006_m7"
down_revision: str | Sequence[str] | None = "0005_m6"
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
ALGORITHMS = ("uniform", "lin_ts", "lin_ucb", "non_contextual_ts", "fixed_arm")
POLICY_CHANGES = ("initial", "update", "rollback")
EPS = "1e-9"
TABLES = ("core.learning_policies", "core.strategy_choices", "core.verified_rewards")


def _in(column: str, values: Sequence[str]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


def _created() -> sa.Column[object]:
    return sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()"))


def _tables(md: sa.MetaData) -> None:
    sa.Table("artifacts", md, sa.Column("sha256", sa.Text, primary_key=True), schema="core")
    sa.Table(
        "learning_policies",
        md,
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
    sa.Table(
        "strategy_choices",
        md,
        sa.Column("id", UUID(as_uuid=False), primary_key=True, comment="StrategyChoice.choice_id"),
        sa.Column(
            "learning_policy_id", UUID(as_uuid=False), sa.ForeignKey("core.learning_policies.id"), nullable=False
        ),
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
    sa.Table(
        "verified_rewards",
        md,
        sa.Column("id", sa.Text, primary_key=True, comment="VerifiedReward.reward_id"),
        sa.Column("choice_id", UUID(as_uuid=False), sa.ForeignKey("core.strategy_choices.id"), nullable=False),
        sa.Column(
            "comparison_ids", ARRAY(UUID(as_uuid=False)), nullable=False, comment="sealed.evaluation_comparisons"
        ),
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


FUNCTIONS = (
    r"""
CREATE FUNCTION core.guard_learning_policy() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    latest core.learning_policies;
    target core.learning_policies;
    p jsonb := NEW.payload;
BEGIN
    IF NEW.actor <> current_user THEN
        RAISE EXCEPTION 'a policy version is stamped with its own actor' USING ERRCODE = 'EV002';
    END IF;
    PERFORM pg_advisory_xact_lock(hashtextextended('policy:' || NEW.family, 0));
    SELECT * INTO latest FROM core.learning_policies WHERE family = NEW.family ORDER BY version DESC LIMIT 1;
    IF NEW.version <> coalesce(latest.version, 0) + 1 OR NEW.parent_id IS DISTINCT FROM latest.id
       OR (NEW.kind = 'initial') <> (latest.id IS NULL) THEN
        RAISE EXCEPTION 'policy % must extend the latest version of family %', NEW.id, NEW.family
            USING ERRCODE = 'EV002';
    END IF;
    IF latest.id IS NOT NULL AND (NEW.selector <> latest.selector
                                  OR NEW.feature_spec_hash <> latest.feature_spec_hash) THEN
        RAISE EXCEPTION 'the selector and features of family % are frozen', NEW.family USING ERRCODE = 'EV002';
    END IF;
    IF NEW.kind = 'update' THEN
        IF NOT EXISTS (
            SELECT 1 FROM core.verified_rewards r JOIN core.strategy_choices c ON c.id = r.choice_id
            WHERE r.id = NEW.reward_id AND c.experiment_id = NEW.family
        ) THEN
            RAISE EXCEPTION 'policy % must learn from a verified reward of its experiment', NEW.id
                USING ERRCODE = 'EV002';
        END IF;
        -- walk the versions whose updates are in the current state (a rollback continues at the restored version)
        IF EXISTS (
            WITH RECURSIVE applied AS (
                SELECT l.* FROM core.learning_policies l WHERE l.id = latest.id
                UNION ALL
                SELECT l.* FROM core.learning_policies l
                JOIN applied a ON l.id = CASE a.kind WHEN 'rollback' THEN a.restored_from ELSE a.parent_id END
            )
            SELECT 1 FROM applied WHERE reward_id = NEW.reward_id
        ) THEN
            RAISE EXCEPTION 'reward % is already part of this policy', NEW.reward_id USING ERRCODE = 'EV002';
        END IF;
    ELSIF NEW.reward_id IS NOT NULL THEN
        RAISE EXCEPTION 'only an update applies a reward' USING ERRCODE = 'EV002';
    END IF;
    IF NEW.kind = 'rollback' THEN
        IF current_user = 'evoloop_learner' THEN
            RAISE EXCEPTION 'the learner cannot roll its own policy back' USING ERRCODE = 'EV001';
        END IF;
        SELECT * INTO target FROM core.learning_policies WHERE id = NEW.restored_from AND family = NEW.family;
        IF target.id IS NULL OR target.id = latest.id OR target.state_hash <> NEW.state_hash THEN
            RAISE EXCEPTION 'a rollback restores the exact state of an earlier version of its family'
                USING ERRCODE = 'EV002';
        END IF;
        IF length(btrim(coalesce(NEW.reason, ''))) = 0 THEN
            RAISE EXCEPTION 'a rollback needs a reason' USING ERRCODE = 'EV002';
        END IF;
    ELSIF NEW.restored_from IS NOT NULL OR NEW.reason IS NOT NULL THEN
        RAISE EXCEPTION 'only a rollback restores a version' USING ERRCODE = 'EV002';
    END IF;
    IF p ->> 'policy_id' IS DISTINCT FROM NEW.id::text OR p ->> 'family' IS DISTINCT FROM NEW.family
       OR (p ->> 'version')::int IS DISTINCT FROM NEW.version OR p ->> 'kind' IS DISTINCT FROM NEW.kind
       OR p ->> 'parent_id' IS DISTINCT FROM NEW.parent_id::text OR p -> 'selector' IS DISTINCT FROM NEW.selector
       OR NEW.selector ->> 'algorithm' IS DISTINCT FROM NEW.algorithm
       OR p ->> 'feature_spec_hash' IS DISTINCT FROM NEW.feature_spec_hash
       OR p ->> 'state_hash' IS DISTINCT FROM NEW.state_hash OR p ->> 'reward_id' IS DISTINCT FROM NEW.reward_id
       OR p ->> 'restored_from' IS DISTINCT FROM NEW.restored_from::text
       OR p ->> 'reason' IS DISTINCT FROM NEW.reason THEN
        RAISE EXCEPTION 'policy % payload does not match its columns', NEW.id USING ERRCODE = 'EV002';
    END IF;
    RETURN NEW;
END $$
""",
    r"""
CREATE FUNCTION core.audit_learning_policy() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    INSERT INTO audit.audit_log (action, entity_type, entity_id, details)
    VALUES ('policy.' || NEW.kind, 'learning_policy', NEW.id::text,
            jsonb_build_object('family', NEW.family, 'version', NEW.version, 'state_hash', NEW.state_hash,
                               'reward_id', NEW.reward_id, 'restored_from', NEW.restored_from,
                               'reason', NEW.reason));
    RETURN NULL;
END $$
""",
    r"""
CREATE FUNCTION core.guard_strategy_choice() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    policy core.learning_policies;
    p jsonb := NEW.payload;
BEGIN
    PERFORM pg_advisory_xact_lock(hashtextextended('policy:' || NEW.experiment_id, 0));
    SELECT * INTO policy FROM core.learning_policies WHERE family = NEW.experiment_id ORDER BY version DESC LIMIT 1;
    IF policy.id IS DISTINCT FROM NEW.learning_policy_id THEN
        RAISE EXCEPTION 'choice % must be made by the current policy of experiment %', NEW.id, NEW.experiment_id
            USING ERRCODE = 'EV002';
    END IF;
    IF NOT policy.selector -> 'arms' ? NEW.arm THEN
        RAISE EXCEPTION 'policy % has no arm %', policy.id, NEW.arm USING ERRCODE = 'EV002';
    END IF;
    IF p ->> 'choice_id' IS DISTINCT FROM NEW.id::text
       OR p ->> 'learning_policy_id' IS DISTINCT FROM NEW.learning_policy_id::text
       OR p ->> 'experiment_id' IS DISTINCT FROM NEW.experiment_id
       OR (p ->> 'generation')::int IS DISTINCT FROM NEW.generation OR p ->> 'arm' IS DISTINCT FROM NEW.arm
       OR (p ->> 'propensity')::double precision IS DISTINCT FROM NEW.propensity
       OR (p ->> 'rng_seed')::bigint IS DISTINCT FROM NEW.rng_seed THEN
        RAISE EXCEPTION 'choice % payload does not match its columns', NEW.id USING ERRCODE = 'EV002';
    END IF;
    RETURN NEW;
END $$
""",
    r"""
CREATE FUNCTION core.guard_candidate_choice() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    choice core.strategy_choices;
BEGIN
    IF TG_OP = 'INSERT' AND (NEW.payload ->> 'choice_id' IS DISTINCT FROM NEW.choice_id
        OR (NEW.payload ->> 'generation_cost_usd')::double precision IS DISTINCT FROM NEW.generation_cost_usd) THEN
        RAISE EXCEPTION 'candidate % payload does not match its choice or cost', NEW.id USING ERRCODE = 'EV002';
    END IF;
    IF NEW.choice_id IS NULL THEN
        RETURN NEW;
    END IF;
    PERFORM pg_advisory_xact_lock(hashtextextended('choice:' || NEW.choice_id, 0));
    IF TG_OP = 'INSERT' THEN
        SELECT * INTO choice FROM core.strategy_choices WHERE id::text = NEW.choice_id;
        IF choice.id IS NULL OR choice.arm <> NEW.strategy OR choice.experiment_id IS DISTINCT FROM NEW.scope THEN
            RAISE EXCEPTION 'candidate % must use the arm and experiment of an existing choice', NEW.id
                USING ERRCODE = 'EV002';
        END IF;
        IF NEW.generation_cost_usd IS NULL THEN
            RAISE EXCEPTION 'a candidate made for a choice states its measured generation cost' USING ERRCODE = 'EV002';
        END IF;
    END IF;
    IF (TG_OP = 'INSERT' OR (NEW.status = 'screening' AND OLD.status <> 'screening'))
       AND EXISTS (SELECT 1 FROM core.verified_rewards WHERE choice_id::text = NEW.choice_id) THEN
        RAISE EXCEPTION 'the reward of choice % is already issued', NEW.choice_id USING ERRCODE = 'EV002';
    END IF;
    RETURN NEW;
END $$
""",
    r"""
CREATE FUNCTION core.guard_verified_reward() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    experiment text;
    k jsonb := NEW.config;
    p jsonb := NEW.payload;
    c jsonb := NEW.payload -> 'components';
    ok boolean;
    spent double precision;
BEGIN
    IF current_user = 'evoloop_learner' THEN
        RAISE EXCEPTION 'the learner cannot issue rewards' USING ERRCODE = 'EV001';
    END IF;
    IF NEW.actor <> current_user THEN
        RAISE EXCEPTION 'a reward is stamped with its own actor' USING ERRCODE = 'EV002';
    END IF;
    SELECT experiment_id INTO experiment FROM core.strategy_choices WHERE id = NEW.choice_id;
    PERFORM pg_advisory_xact_lock(hashtextextended('reward:' || experiment, 0));
    PERFORM pg_advisory_xact_lock(hashtextextended('choice:' || NEW.choice_id, 0));
    IF EXISTS (
        SELECT 1 FROM core.verified_rewards r JOIN core.strategy_choices s ON s.id = r.choice_id
        WHERE s.experiment_id = experiment AND r.config <> k
    ) THEN
        RAISE EXCEPTION 'the reward definition of experiment % is frozen', experiment USING ERRCODE = 'EV002';
    END IF;
    IF EXISTS (
        SELECT 1 FROM core.candidates d WHERE d.choice_id = NEW.choice_id::text AND (
            d.status IN ('screening', 'confirming')
            OR (d.status IN ('proposed', 'awaiting_approval') AND EXISTS (
                SELECT 1 FROM core.active_pointers a JOIN core.agent_versions v ON v.id = a.version_id
                WHERE a.experiment_id = experiment AND v.content_hash = d.parent_version_hash)))
    ) THEN
        RAISE EXCEPTION 'choice % still has candidates to evaluate', NEW.choice_id USING ERRCODE = 'EV002';
    END IF;
    IF cardinality(NEW.comparison_ids) = 0
       OR ARRAY(SELECT unnest(NEW.comparison_ids) ORDER BY 1) IS DISTINCT FROM ARRAY(
        SELECT e.id FROM sealed.evaluation_comparisons e JOIN core.candidates d ON d.id = e.candidate_id
        WHERE d.choice_id = NEW.choice_id::text ORDER BY 1
    ) THEN
        RAISE EXCEPTION 'reward % must cite every comparison of its choice, and only those', NEW.id
            USING ERRCODE = 'EV002';
    END IF;
    SELECT (SELECT sum(generation_cost_usd) FROM core.candidates WHERE choice_id = NEW.choice_id::text)
           + (SELECT sum(cost_usd) FROM sealed.evaluation_comparisons WHERE id = ANY (NEW.comparison_ids)) INTO spent;
    WITH per AS (
        SELECT f.paired_diff AS delta_p,
               (k ->> 'lambda_cost')::double precision * t.total
                   / (k ->> 'reference_cost_usd')::double precision AS cost,
               (k ->> 'lambda_regression')::double precision * f.regression_rate AS regression,
               CASE WHEN t.unsafe THEN (k ->> 'lambda_safety')::double precision ELSE 0 END AS safety, t.unsafe
        FROM (
            SELECT d.id, d.generation_cost_usd + sum(e.cost_usd) AS total, bool_or(e.safety_violations > 0) AS unsafe
            FROM core.candidates d JOIN sealed.evaluation_comparisons e ON e.candidate_id = d.id
            WHERE d.choice_id = NEW.choice_id::text GROUP BY d.id, d.generation_cost_usd
        ) t
        JOIN LATERAL (
            SELECT paired_diff, regression_rate FROM sealed.evaluation_comparisons
            WHERE candidate_id = t.id ORDER BY (stage = 'confirm') DESC LIMIT 1
        ) f ON true
    ), scored AS (
        SELECT *, delta_p - cost - regression - safety AS raw,
               CASE WHEN unsafe THEN -1 ELSE greatest(-1, least(1, delta_p - cost - regression - safety)) END AS clipped
        FROM per
    ), aggregated AS (
        SELECT delta_p, cost, regression, safety, raw, clipped FROM scored
        WHERE k ->> 'aggregate' = 'max' AND clipped >= (SELECT max(clipped) FROM scored) - @EPS@
        UNION ALL
        SELECT avg(delta_p), avg(cost), avg(regression), avg(safety), avg(raw), avg(clipped) FROM scored
        WHERE k ->> 'aggregate' = 'mean'
    )
    SELECT EXISTS (
        SELECT 1 FROM aggregated
        WHERE abs(delta_p - (c ->> 'delta_p')::double precision) <= @EPS@
          AND abs(cost - (c ->> 'cost_term')::double precision) <= @EPS@
          AND abs(regression - (c ->> 'regression_term')::double precision) <= @EPS@
          AND abs(safety - (c ->> 'safety_term')::double precision) <= @EPS@
          AND abs(raw - (c ->> 'raw')::double precision) <= @EPS@
          AND abs(clipped - NEW.reward) <= @EPS@
    ) INTO ok;
    IF ok IS NOT TRUE THEN
        RAISE EXCEPTION 'reward % does not follow from its comparisons', NEW.id USING ERRCODE = 'EV002';
    END IF;
    IF (abs(spent - NEW.cost_usd) <= @EPS@) IS NOT TRUE THEN
        RAISE EXCEPTION 'reward % misstates the cost of its choice', NEW.id USING ERRCODE = 'EV002';
    END IF;
    IF p ->> 'reward_id' IS DISTINCT FROM NEW.id OR p ->> 'choice_id' IS DISTINCT FROM NEW.choice_id::text
       OR (p ->> 'reward')::double precision IS DISTINCT FROM NEW.reward
       OR (c ->> 'clipped')::double precision IS DISTINCT FROM NEW.reward
       OR (p ->> 'cost_usd')::double precision IS DISTINCT FROM NEW.cost_usd
       OR ARRAY(SELECT jsonb_array_elements_text(p -> 'comparison_ids'))
          IS DISTINCT FROM NEW.comparison_ids::text[] THEN
        RAISE EXCEPTION 'reward % payload does not match its columns', NEW.id USING ERRCODE = 'EV002';
    END IF;
    RETURN NEW;
END $$
""",
)

VIEW = """
CREATE VIEW core.improvement_episodes AS
SELECT ch.id AS choice_id, ch.experiment_id, ch.generation, ch.arm, ch.learning_policy_id,
       ARRAY(SELECT c.id FROM core.candidates c WHERE c.choice_id = ch.id::text ORDER BY c.id) AS candidate_ids,
       (SELECT c.id FROM core.candidates c WHERE c.choice_id = ch.id::text AND c.status = 'promoted'
        ORDER BY c.id LIMIT 1) AS promoted_candidate_id,
       r.id AS reward_id, r.reward, r.cost_usd, r.payload -> 'components' AS reward_components, ch.created_at
FROM core.strategy_choices ch LEFT JOIN core.verified_rewards r ON r.choice_id = ch.id
"""

TRIGGERS = (
    "CREATE TRIGGER core_learning_policies_guard BEFORE INSERT ON core.learning_policies"
    " FOR EACH ROW EXECUTE FUNCTION core.guard_learning_policy()",
    "CREATE TRIGGER core_learning_policies_audit AFTER INSERT ON core.learning_policies"
    " FOR EACH ROW EXECUTE FUNCTION core.audit_learning_policy()",
    "CREATE TRIGGER core_strategy_choices_guard BEFORE INSERT ON core.strategy_choices"
    " FOR EACH ROW EXECUTE FUNCTION core.guard_strategy_choice()",
    "CREATE TRIGGER core_verified_rewards_guard BEFORE INSERT ON core.verified_rewards"
    " FOR EACH ROW EXECUTE FUNCTION core.guard_verified_reward()",
    "CREATE TRIGGER core_candidates_choice BEFORE INSERT OR UPDATE ON core.candidates"
    " FOR EACH ROW EXECUTE FUNCTION core.guard_candidate_choice()",
)

GRANTS = (
    "GRANT SELECT, INSERT ON core.learning_policies, core.strategy_choices TO evoloop_learner",
    "GRANT SELECT ON core.learning_policies, core.strategy_choices TO evoloop_eval",
    "GRANT SELECT ON core.verified_rewards TO evoloop_learner",
    "GRANT SELECT, INSERT ON core.verified_rewards TO evoloop_eval",
    "GRANT SELECT ON core.improvement_episodes TO evoloop_learner, evoloop_eval",
)


def _sql(statement: str) -> None:
    op.get_bind().exec_driver_sql(statement.strip())


def upgrade() -> None:
    md = sa.MetaData()
    _tables(md)
    md.create_all(op.get_bind(), tables=[t for t in md.sorted_tables if t.fullname in TABLES])
    _sql(
        "ALTER TABLE core.candidates ADD COLUMN generation_cost_usd double precision"
        " CONSTRAINT ck_candidates_generation_cost CHECK (generation_cost_usd >= 0)"
    )
    _sql("COMMENT ON COLUMN core.candidates.generation_cost_usd IS 'measured; required with a choice_id (M7)'")
    _sql("CREATE INDEX ix_candidates_choice ON core.candidates (choice_id)")
    for statement in (*FUNCTIONS, VIEW, *TRIGGERS, *GRANTS):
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
    _sql("DROP TRIGGER core_candidates_choice ON core.candidates")
    _sql("DROP VIEW core.improvement_episodes")
    for table in reversed(TABLES):
        _sql(f"DROP TABLE {table}")
    for name in (
        "guard_learning_policy",
        "audit_learning_policy",
        "guard_strategy_choice",
        "guard_candidate_choice",
        "guard_verified_reward",
    ):
        _sql(f"DROP FUNCTION core.{name}()")
    _sql("DROP INDEX core.ix_candidates_choice")
    _sql("ALTER TABLE core.candidates DROP COLUMN generation_cost_usd")
