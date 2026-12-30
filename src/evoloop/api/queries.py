"""Read models: SQL over the core and sealed schemas, through the evaluation login in read-only transactions.

**Blinding.** While a study is running, nobody may look at its test results: a person who sees them could stop, change
or extend the study because of them. :func:`blinded` names every experiment of a study with unfinished runs. Its test
runs, their events, artifacts and grades, and its checkpoint results are withheld by every function here. Selection
results are not blinded; they decide promotions while the study runs and are part of the evolution history.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Final, cast
from uuid import UUID

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID as sa_uuid  # noqa: N811 - next to uuid.UUID
from sqlalchemy.ext.asyncio import AsyncConnection

from evoloop.api import schemas as s
from evoloop.api.problems import ApiError, not_found
from evoloop.contracts.candidate import Candidate
from evoloop.contracts.enums import (
    ApprovalState,
    CandidateStatus,
    Decision,
    EvalStage,
    MemoryType,
    RunOutcome,
    RunPurpose,
    SkillValidationStatus,
)
from evoloop.contracts.evaluation import EvaluationComparison, RewardComponents, TaskEvaluation
from evoloop.contracts.events import TRAJECTORY_EVENT_ADAPTER, TrajectoryEvent
from evoloop.contracts.experience import Experience
from evoloop.contracts.experiment import ExperimentConfig
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.memory import MEMORY_ITEM_ADAPTER
from evoloop.contracts.meta import LearningPolicyRecord, StrategyChoice
from evoloop.contracts.metrics import MetricValue, TaskOutcome
from evoloop.contracts.model import Usage
from evoloop.contracts.skill import Skill, SkillTrial
from evoloop.contracts.study import CheckpointResult, EnvironmentManifest, StudyPlan
from evoloop.contracts.task import ExecutionLimits, RepositoryRef
from evoloop.contracts.tools import TestSummary
from evoloop.db import sealed_tables as sealed
from evoloop.db import tables as core
from evoloop.metrics.core import (
    generation_learning_efficiency,
    heldout_generalization,
    improvement_acceptance_rate,
    learning_efficiency,
    success_rate,
)

COMPLETED: Final = "completed"
STORES = (core.core_trajectories, sealed.sealed_trajectories)
WITHHELD: Final = (
    "Test results are withheld: this study still has unfinished runs, and looking at results before a study is "
    "complete can bias it."
)
MAX_GRAPH = 600
Row = Any


async def _all(conn: AsyncConnection, stmt: sa.Executable) -> Sequence[Row]:
    return (await conn.execute(stmt)).all()


def _cut[T](rows: Sequence[Row], limit: int, items: list[T], key: str = "id") -> s.Page[T]:
    """One page out of ``limit + 1`` rows."""
    more = len(rows) > limit
    return s.Page(items=items[:limit], next_cursor=str(getattr(rows[limit - 1], key)) if more else None)


# ------------------------------------------------------------------ blinding


@dataclass(frozen=True)
class Study:
    plan_hash: str
    name: str
    kind: str
    planned: int
    experiments: tuple[str, ...]
    completed: frozenset[str]

    @property
    def open(self) -> bool:
        return len(self.completed) < self.planned


async def studies(conn: AsyncConnection) -> dict[str, Study]:
    e, st = sealed.experiments.c, sealed.experiment_steps.c
    done = sa.exists().where(st.experiment_id == e.id, st.key == COMPLETED)
    rows = await _all(conn, sa.select(e.id, e.plan_hash, e.plan, done.label("done")).order_by(e.id))
    groups: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        groups[r.plan_hash].append(r)
    return {
        h: Study(
            plan_hash=h,
            name=str(g[0].plan["name"]),
            kind=str(g[0].plan["kind"]),
            planned=len(g[0].plan["runs"]),
            experiments=tuple(str(r.id) for r in g),
            completed=frozenset(str(r.id) for r in g if r.done),
        )
        for h, g in groups.items()
    }


async def blinded(conn: AsyncConnection) -> frozenset[str]:
    """Experiments whose test results must not be shown yet."""
    return frozenset(e for study in (await studies(conn)).values() if study.open for e in study.experiments)


def _refuse_blinded(row: Row, hidden: Collection[str]) -> None:
    if row.purpose == RunPurpose.TEST_EVAL.value and row.experiment_id in hidden:
        raise ApiError(HTTPStatus.FORBIDDEN, WITHHELD)


# ------------------------------------------------------------------ trajectories


@dataclass(frozen=True)
class TrajectoryFilter:
    purpose: RunPurpose | None = None
    outcome: RunOutcome | None = None
    task_id: str | None = None
    experiment_id: str | None = None
    agent_version_hash: str | None = None
    running: bool | None = None


def _headers(hidden: Collection[str], where: TrajectoryFilter, *, after: str | None = None) -> sa.Subquery:
    """Trajectory headers of both schemas, without the blinded ones."""
    parts = []
    for tables in STORES:
        t = tables.trajectories
        stmt = sa.select(t)
        if tables.schema == "sealed" and hidden:
            stmt = stmt.where(
                sa.or_(
                    t.c.purpose != RunPurpose.TEST_EVAL.value,
                    t.c.experiment_id.is_(None),
                    t.c.experiment_id.not_in(sorted(hidden)),
                )
            )
        for column, value in (
            (t.c.purpose, where.purpose),
            (t.c.outcome, where.outcome),
            (t.c.task_id, where.task_id),
            (t.c.experiment_id, where.experiment_id),
            (t.c.agent_version_hash, where.agent_version_hash),
        ):
            if value is not None:
                stmt = stmt.where(column == str(value))
        if where.running is not None:
            stmt = stmt.where(t.c.finalized.is_(not where.running))
        if after is not None:
            stmt = stmt.where(t.c.id < after)
        parts.append(stmt)
    return sa.union_all(*parts).subquery("headers")


async def _event_stats(conn: AsyncConnection, ids: Collection[str]) -> dict[str, Row]:
    out: dict[str, Row] = {}
    for tables in STORES:
        e = tables.events.c
        stmt = (
            sa.select(e.trajectory_id, sa.func.count().label("n"), sa.func.max(e.ts).label("last"))
            .where(e.trajectory_id.in_(sorted(ids)))
            .group_by(e.trajectory_id)
        )
        out |= {str(r.trajectory_id): r for r in await _all(conn, stmt)}
    return out


def _grade(e: TaskEvaluation) -> s.GradeOut:
    return s.GradeOut(
        task_id=e.task_id,
        repeat_idx=e.repeat_idx,
        trajectory_id=e.trajectory_id,
        outcome=e.outcome,
        attribution=e.attribution,
        passed=e.passed,
        hidden_tests=e.hidden_tests,
        regression_tests=e.regression_tests,
        security_violation=e.security.violation,
    )


async def _grades(conn: AsyncConnection, rows: Iterable[Row], hidden: Collection[str]) -> dict[str, s.GradeOut]:
    """Stored grades of these runs: selection runs from their evaluations, test runs from checkpoint results."""
    wanted = {str(r.id): r for r in rows if r.purpose in core_sealed_purposes()}
    if not wanted:
        return {}
    te = sealed.task_evaluations.c
    found = await _all(conn, sa.select(te.payload).where(te.trajectory_id.in_(sorted(wanted))))
    out = [TaskEvaluation.model_validate(r.payload) for r in found]
    tested = {
        r.experiment_id
        for r in wanted.values()
        if r.purpose == RunPurpose.TEST_EVAL.value and r.experiment_id and r.experiment_id not in hidden
    }
    if tested:
        for results in (await _results(conn, tested)).values():
            out += [e for result in results for e in result.evaluations if e.trajectory_id in wanted]
    return {e.trajectory_id: _grade(e) for e in out}


async def _verdicts(conn: AsyncConnection, rows: Iterable[Row]) -> dict[str, bool]:
    """Whether training and skill-trial runs passed. The learner's own runs keep no grade, only this in the journal."""
    own = {RunPurpose.TRAIN.value, RunPurpose.SKILL_TRIAL.value}
    wanted = {str(r.id): r.experiment_id for r in rows if r.purpose in own and r.experiment_id}
    if not wanted:
        return {}
    st = sealed.experiment_steps.c
    kind = sa.or_(st.key.like("%/train/%"), st.key.like("%/pair/%"))
    query = sa.select(st.payload).where(st.experiment_id.in_(sorted(set(wanted.values()))), kind)
    out: dict[str, bool] = {}
    for r in await _all(conn, query):
        for run in (r.payload, r.payload.get("with"), r.payload.get("without")):
            if run and run.get("trajectory_id") in wanted and run.get("passed") is not None:
                out[run["trajectory_id"]] = run["passed"]
    return out


def core_sealed_purposes() -> frozenset[str]:
    return frozenset(p.value for p in core.SEALED_PURPOSES)


def _trajectory(r: Row, stats: Mapping[str, Row], passed: Mapping[str, bool]) -> s.TrajectoryOut:
    seen = stats.get(str(r.id))
    tests = None
    if r.visible_passed is not None:
        tests = TestSummary(
            passed=r.visible_passed, failed=r.visible_failed, errors=r.visible_errors, skipped=r.visible_skipped
        )
    return s.TrajectoryOut(
        trajectory_id=str(r.id),
        task_id=r.task_id,
        purpose=RunPurpose(r.purpose),
        agent_version_hash=r.agent_version_hash,
        experiment_id=r.experiment_id,
        seed=r.seed,
        repeat_idx=r.repeat_idx,
        started_at=r.started_at,
        ended_at=r.ended_at,
        last_event_at=None if seen is None else seen.last,
        events=0 if seen is None else seen.n,
        finalized=r.finalized,
        outcome=None if r.outcome is None else RunOutcome(r.outcome),
        visible_tests=tests,
        passed=passed.get(str(r.id)),
        usage=Usage(
            prompt_tokens=r.tokens_prompt,
            completion_tokens=r.tokens_completion,
            cached_tokens=r.tokens_cached,
            reasoning_tokens=r.tokens_reasoning,
        ),
        cost_usd=r.cost_usd,
        wall_ms=r.wall_ms,
        sandbox_ms=r.sandbox_ms,
    )


async def trajectories(
    conn: AsyncConnection, where: TrajectoryFilter, after: str | None, limit: int
) -> s.Page[s.TrajectoryOut]:
    """Newest first (ids are UUIDv7)."""
    hidden = await blinded(conn)
    h = _headers(hidden, where, after=after)
    rows = await _all(conn, sa.select(h).order_by(h.c.id.desc()).limit(limit + 1))
    stats = await _event_stats(conn, {str(r.id) for r in rows})
    grades = await _grades(conn, rows, hidden)
    passed = await _verdicts(conn, rows) | {i: g.passed for i, g in grades.items()}
    return _cut(rows, limit, [_trajectory(r, stats, passed) for r in rows])


async def _locate(conn: AsyncConnection, trajectory_id: str) -> tuple[core.TrajectoryTables, Row]:
    """The run and its schema; blinded runs are refused with the reason."""
    for tables in STORES:
        t = tables.trajectories
        row = (await conn.execute(sa.select(t).where(t.c.id == trajectory_id))).first()
        if row is not None:
            if tables.schema == "sealed":
                _refuse_blinded(row, await blinded(conn))
            return tables, row
    raise not_found("trajectory", trajectory_id)


async def trajectory(conn: AsyncConnection, trajectory_id: str) -> s.TrajectoryDetail:
    tables, row = await _locate(conn, trajectory_id)
    m, cfg = tables.model_configs.c, core.model_configs.c
    models = await _all(
        conn,
        sa.select(m.workload, cfg.model_id)
        .join(core.model_configs, cfg.content_hash == m.model_config_hash)
        .where(m.trajectory_id == trajectory_id)
        .order_by(m.workload),
    )
    grades = await _grades(conn, [row], ())
    passed = await _verdicts(conn, [row]) | {i: g.passed for i, g in grades.items()}
    return s.TrajectoryDetail(
        header=_trajectory(row, await _event_stats(conn, [trajectory_id]), passed),
        repository=RepositoryRef.model_validate(row.repository),
        limits=ExecutionLimits.model_validate(row.limits),
        models={r.workload: r.model_id for r in models},
        memory_snapshot_id=row.memory_snapshot_id,
        learning_policy_id=row.learning_policy_id,
        final_patch_ref=row.final_patch_ref,
        grade=grades.get(trajectory_id),
    )


async def events(
    conn: AsyncConnection, trajectory_id: str, after_seq: int, limit: int
) -> tuple[list[TrajectoryEvent], bool]:
    """Events after ``after_seq`` in order, and whether the run is finished."""
    tables, row = await _locate(conn, trajectory_id)
    e = tables.events.c
    rows = await _all(
        conn,
        sa.select(e.payload).where(e.trajectory_id == trajectory_id, e.seq > after_seq).order_by(e.seq).limit(limit),
    )
    return [TRAJECTORY_EVENT_ADAPTER.validate_python(r.payload) for r in rows], bool(row.finalized)


async def artifact_record(conn: AsyncConnection, trajectory_id: str, ref: str) -> Row:
    """The artifact's record, only if an event of this run or its final patch refers to it. Grading evidence (hidden
    tests' output) is never referred to by a run, so it cannot be reached here."""
    tables, row = await _locate(conn, trajectory_id)
    e, a = tables.events.c, tables.artifacts.c
    cited = (
        sa.select(sa.literal(1))
        .where(e.trajectory_id == trajectory_id, sa.literal(ref) == sa.any_(e.artifact_refs))
        .limit(1)
    )
    if row.final_patch_ref != ref and (await conn.execute(cited)).first() is None:
        raise not_found("artifact", f"{ref} of trajectory {trajectory_id}")
    return (await conn.execute(sa.select(a.sha256, a.size, a.media_type).where(a.sha256 == ref))).one()


# ------------------------------------------------------------------ experiences and memory


async def experiences(
    conn: AsyncConnection, filters: Mapping[str, str | None], after: str | None, limit: int
) -> s.Page[s.ExperienceOut]:
    x, t, m = core.experiences.c, core.core_trajectories.trajectories.c, core.cluster_members.c
    stmt = (
        sa.select(core.experiences, t.task_id, t.experiment_id, m.cluster_id)
        .join(core.core_trajectories.trajectories, t.id == x.trajectory_id)
        .outerjoin(core.cluster_members, m.experience_id == x.id)
        .order_by(x.id.desc())
        .limit(limit + 1)
    )
    columns: dict[str, sa.ColumnElement[Any]] = {
        "kind": x.kind,
        "category": x.category,
        "attribution": x.attribution,
        "status": x.status,
        "trajectory_id": x.trajectory_id,
        "experiment_id": t.experiment_id,
        "cluster_id": m.cluster_id,
    }
    for name, value in filters.items():
        if value is not None:
            stmt = stmt.where(columns[name] == value)
    if after is not None:
        stmt = stmt.where(x.id < after)
    rows = await _all(conn, stmt)
    items = []
    for r in rows:
        cluster = None if r.cluster_id is None else str(r.cluster_id)
        items.append(
            s.ExperienceOut(
                experience=Experience.model_validate(dict(r.payload) | {"status": r.status, "cluster_id": cluster}),
                task_id=r.task_id,
                experiment_id=r.experiment_id,
                signal=r.signal,
                created_at=r.created_at,
            )
        )
    return _cut(rows, limit, items)


async def clusters(conn: AsyncConnection, experiment_id: str | None) -> list[s.ClusterOut]:
    k, m, x = core.experience_clusters.c, core.cluster_members.c, core.experiences.c
    t = core.core_trajectories.trajectories.c
    stmt = (
        sa.select(
            k.id,
            k.category,
            k.scope,
            sa.func.count(x.id).label("n"),
            sa.func.count(sa.distinct(x.trajectory_id)).label("runs"),
            sa.func.array_agg(sa.distinct(t.task_id)).label("tasks"),
        )
        .join(core.cluster_members, m.cluster_id == k.id)
        .join(core.experiences, x.id == m.experience_id)
        .join(core.core_trajectories.trajectories, t.id == x.trajectory_id)
        .group_by(k.id, k.category, k.scope)
        .order_by(sa.desc("n"), k.id)
    )
    if experiment_id is not None:
        stmt = stmt.where(k.scope == experiment_id)
    return [
        s.ClusterOut(
            cluster_id=str(r.id),
            category=r.category,
            scope=r.scope,
            experiences=r.n,
            trajectories=r.runs,
            tasks=sorted(r.tasks),
        )
        for r in await _all(conn, stmt)
    ]


def _memory(r: Row, retrievals: Mapping[str, int]) -> s.MemoryOut:
    valid_to = None if r.valid_to is None else r.valid_to.isoformat()
    payload = dict(r.payload) | {"status": r.status, "valid_to": valid_to}
    return s.MemoryOut(
        item=MEMORY_ITEM_ADAPTER.validate_python(payload),
        text=r.text,
        scope=r.scope,
        retrievals=retrievals.get(str(r.id), 0),
    )


async def _retrievals(conn: AsyncConnection, ids: Collection[str]) -> dict[str, int]:
    if not ids:
        return {}
    item = sa.func.unnest(core.retrieval_logs.c.item_ids, type_=sa_uuid(as_uuid=False)).label("item")
    each = sa.select(item).subquery()
    rows = await _all(
        conn,
        sa.select(each.c.item, sa.func.count().label("n")).where(each.c.item.in_(sorted(ids))).group_by(each.c.item),
    )
    return {str(r.item): r.n for r in rows}


async def memory(
    conn: AsyncConnection, filters: Mapping[str, str | None], after: str | None, limit: int
) -> s.Page[s.MemoryOut]:
    m = core.memory_items.c
    stmt = sa.select(core.memory_items).order_by(m.id.desc()).limit(limit + 1)
    for name, value in filters.items():
        if value is not None:
            stmt = stmt.where(m[name] == value)
    if after is not None:
        stmt = stmt.where(m.id < after)
    rows = await _all(conn, stmt)
    uses = await _retrievals(conn, {str(r.id) for r in rows})
    return _cut(rows, limit, [_memory(r, uses) for r in rows])


async def memory_summary(conn: AsyncConnection) -> list[s.MemorySummary]:
    m = core.memory_items.c
    stmt = (
        sa.select(m.memory_type, m.status, m.scope, sa.func.count().label("items"))
        .group_by(m.memory_type, m.status, m.scope)
        .order_by(m.scope, m.memory_type, m.status)
    )
    return [s.MemorySummary.model_validate(dict(r._mapping)) for r in await _all(conn, stmt)]


async def knowledge_graph(conn: AsyncConnection, scope: str | None) -> s.Graph:
    """What each memory item was derived from: items, clusters, experiences and trajectories."""
    m, p = core.memory_items.c, core.provenance_links.c
    stmt = sa.select(core.memory_items).order_by(m.id.desc()).limit(MAX_GRAPH)
    if scope is not None:
        stmt = stmt.where(m.scope == scope)
    items = await _all(conn, stmt)
    nodes: dict[str, s.GraphNode] = {
        str(r.id): s.GraphNode(id=str(r.id), kind=r.memory_type, label=r.text[:160], status=r.status) for r in items
    }
    edges = [
        s.GraphEdge(source=str(r.supersedes), target=str(r.id), relation="superseded_by")
        for r in items
        if r.supersedes is not None and str(r.supersedes) in nodes
    ]
    links = await _all(
        conn,
        sa.select(core.provenance_links)
        .where(p.item_id.in_([r.id for r in items]))
        .order_by(p.item_id, p.source_type, p.source_id)
        .limit(MAX_GRAPH + 1),
    )
    for r in links[:MAX_GRAPH]:
        nodes.setdefault(r.source_id, s.GraphNode(id=r.source_id, kind=r.source_type, label=r.source_id))
        edges.append(s.GraphEdge(source=r.source_id, target=str(r.item_id), relation=r.relation))
    await _label(conn, nodes)
    truncated = len(items) == MAX_GRAPH or len(links) > MAX_GRAPH
    return s.Graph(nodes=list(nodes.values()), edges=edges, truncated=truncated)


async def _label(conn: AsyncConnection, nodes: dict[str, s.GraphNode]) -> None:
    """Readable labels for provenance sources: the lesson, the failure category or the task."""

    def ids(kind: str) -> list[str]:
        return [n.id for n in nodes.values() if n.kind == kind and _is_uuid(n.id)]

    x, k, t = core.experiences.c, core.experience_clusters.c, core.core_trajectories.trajectories.c
    lesson = sa.func.coalesce(x.payload["lesson"].astext, x.payload["root_cause_hypothesis"].astext)
    for kind, stmt in (
        ("experience", sa.select(x.id, lesson.label("label")).where(x.id.in_(ids("experience")))),
        ("cluster", sa.select(k.id, k.category.label("label")).where(k.id.in_(ids("cluster")))),
        ("trajectory", sa.select(t.id, t.task_id.label("label")).where(t.id.in_(ids("trajectory")))),
    ):
        for r in await _all(conn, stmt):
            nodes[str(r.id)] = s.GraphNode(id=str(r.id), kind=kind, label=str(r.label)[:160])


def _is_uuid(value: str) -> bool:
    try:
        UUID(value)
    except ValueError:
        return False
    return True


async def skills(
    conn: AsyncConnection, status: str | None, scope: str | None, after: str | None, limit: int
) -> s.Page[s.SkillOut]:
    k, t = core.skills.c, core.skill_trials.c
    stmt = sa.select(core.skills).order_by(k.id.desc()).limit(limit + 1)
    if status is not None:
        stmt = stmt.where(k.status == status)
    if scope is not None:
        stmt = stmt.where(k.scope == scope)
    if after is not None:
        stmt = stmt.where(k.id < after)
    rows = await _all(conn, stmt)
    trials: dict[str, list[SkillTrial]] = defaultdict(list)
    found = sa.select(t.skill_id, t.payload).where(t.skill_id.in_([r.id for r in rows])).order_by(t.id)
    for r in await _all(conn, found):
        trials[str(r.skill_id)].append(SkillTrial.model_validate(r.payload))
    items = [
        s.SkillOut(
            skill=Skill.model_validate(dict(r.payload) | {"validation_status": r.status}),
            scope=r.scope,
            created_at=r.created_at,
            trials=trials[str(r.id)],
        )
        for r in rows
    ]
    return _cut(rows, limit, items)


# ------------------------------------------------------------------ agents, versions, candidates


async def agents(conn: AsyncConnection, after: str | None, limit: int) -> s.Page[s.AgentOut]:
    a, p, v = core.agents.c, core.active_pointers.c, core.agent_versions.c
    stmt = sa.select(core.agents).order_by(a.id.desc()).limit(limit + 1)
    if after is not None:
        stmt = stmt.where(a.id < after)
    rows = await _all(conn, stmt)
    active: dict[str, list[s.ActiveVersion]] = defaultdict(list)
    pointers = (
        sa.select(p.agent_id, p.experiment_id, p.updated_at, v.content_hash)
        .join(core.agent_versions, v.id == p.version_id)
        .where(p.agent_id.in_([r.id for r in rows]))
        .order_by(p.experiment_id)
    )
    for r in await _all(conn, pointers):
        active[str(r.agent_id)].append(
            s.ActiveVersion(experiment_id=r.experiment_id, version_hash=r.content_hash, updated_at=r.updated_at)
        )
    items = [
        s.AgentOut(
            agent_id=str(r.id),
            name=r.name,
            description=r.description,
            experiment_id=r.experiment_id,
            created_at=r.created_at,
            active=active[str(r.id)],
        )
        for r in rows
    ]
    return _cut(rows, limit, items)


async def promotions(conn: AsyncConnection, *where: sa.ColumnElement[bool]) -> list[s.PromotionOut]:
    p = core.promotions.c
    rows = await _all(conn, sa.select(core.promotions).where(*where).order_by(p.id))
    return [
        s.PromotionOut(
            promotion_id=str(r.id),
            kind=r.kind,
            experiment_id=r.experiment_id,
            agent_id=str(r.agent_id),
            candidate_id=None if r.candidate_id is None else str(r.candidate_id),
            from_version_hash=r.from_version_hash,
            to_version_hash=r.to_version_hash,
            comparison_ids=[str(c) for c in r.comparison_ids],
            reason=r.reason,
            actor=r.actor,
            created_at=r.created_at,
        )
        for r in rows
    ]


async def agent_history(conn: AsyncConnection, agent_id: str) -> list[s.PromotionOut]:
    """Every version the agent's active pointer was moved to (or that was refused), in order."""
    a = core.agents.c
    if (await conn.execute(sa.select(a.id).where(a.id == agent_id))).first() is None:
        raise not_found("agent", agent_id)
    return await promotions(conn, core.promotions.c.agent_id == agent_id)


_ABSENT: Final = object()


def changes(before: Any, after: Any, path: str = "") -> list[s.Change]:
    """Leaf differences between two JSON documents."""
    if isinstance(before, dict) and isinstance(after, dict):
        out: list[s.Change] = []
        for key in sorted(before.keys() | after.keys()):
            out += changes(before.get(key, _ABSENT), after.get(key, _ABSENT), f"{path}/{key}")
        return out
    if before == after:
        return []
    return [
        s.Change(
            path=path or "/",
            before=None if before is _ABSENT else before,
            after=None if after is _ABSENT else after,
        )
    ]


async def _bundles(conn: AsyncConnection, hashes: Iterable[str]) -> dict[str, dict[str, Any]]:
    v = core.agent_versions.c
    rows = await _all(conn, sa.select(v.content_hash, v.harness_bundle).where(v.content_hash.in_(sorted(set(hashes)))))
    return {r.content_hash: dict(r.harness_bundle) for r in rows}


async def version(conn: AsyncConnection, version_hash: str) -> s.VersionOut:
    v, edge = core.agent_versions.c, core.agent_lineage.c
    row = (await conn.execute(sa.select(core.agent_versions).where(v.content_hash == version_hash))).first()
    if row is None:
        raise not_found("agent version", version_hash)
    found = await _all(
        conn,
        sa.select(v.content_hash)
        .join(core.agent_lineage, edge.parent_version_id == v.id)
        .where(edge.child_version_id == row.id)
        .order_by(edge.created_at, v.content_hash),
    )
    parents = [str(r.content_hash) for r in found]
    before = (await _bundles(conn, parents[:1])).get(parents[0]) if parents else None
    return s.VersionOut(
        version_hash=version_hash,
        origin=row.origin,
        generation=row.generation,
        created_at=row.created_at,
        git_commit=row.git_commit,
        parents=parents,
        bundle=HarnessBundle.model_validate(row.harness_bundle),
        changes=[] if before is None else changes(before, dict(row.harness_bundle)),
    )


async def _comparisons(conn: AsyncConnection, *where: sa.ColumnElement[bool]) -> dict[str, list[EvaluationComparison]]:
    k = sealed.evaluation_comparisons.c
    out: dict[str, list[EvaluationComparison]] = defaultdict(list)
    stmt = sa.select(k.candidate_id, k.payload).where(*where).order_by(k.created_at, k.id)
    for r in await _all(conn, stmt):
        out[str(r.candidate_id)].append(EvaluationComparison.model_validate(r.payload))
    return out


async def _candidates(conn: AsyncConnection, stmt: sa.Select[Any]) -> list[tuple[Row, s.CandidateOut]]:
    rows = await _all(conn, stmt)
    ids = [r.id for r in rows]
    comparisons = await _comparisons(conn, sealed.evaluation_comparisons.c.candidate_id.in_(ids))
    c, v, h = core.candidates.c, core.agent_versions.c, core.strategy_choices.c
    born = await _all(
        conn,
        sa.select(c.id, sa.func.coalesce(h.generation, v.generation).label("generation"))
        .outerjoin(core.agent_versions, v.content_hash == c.child_version_hash)
        .outerjoin(core.strategy_choices, sa.cast(h.id, sa.Text) == c.choice_id)
        .where(c.id.in_(ids)),
    )
    generation = {str(r.id): r.generation for r in born}
    return [
        (
            r,
            s.CandidateOut(
                candidate=Candidate.model_validate(
                    dict(r.payload) | {"status": r.status, "approval_state": r.approval_state}
                ),
                experiment_id=r.scope,
                generation=generation.get(str(r.id)),
                created_by=r.created_by,
                created_at=r.created_at,
                approval_note=r.approval_note,
                comparisons=comparisons.get(str(r.id), []),
            ),
        )
        for r in rows
    ]


async def candidates(
    conn: AsyncConnection, filters: Mapping[str, str | None], after: str | None, limit: int
) -> s.Page[s.CandidateOut]:
    c = core.candidates.c
    stmt = sa.select(core.candidates).order_by(c.id.desc()).limit(limit + 1)
    for name, value in filters.items():
        if value is not None:
            stmt = stmt.where(c[name] == value)
    if after is not None:
        stmt = stmt.where(c.id < after)
    found = await _candidates(conn, stmt)
    return _cut([r for r, _ in found], limit, [out for _, out in found])


async def candidate(conn: AsyncConnection, candidate_id: str) -> s.CandidateDetail:
    found = await _candidates(conn, sa.select(core.candidates).where(core.candidates.c.id == candidate_id))
    if not found:
        raise not_found("candidate", candidate_id)
    out = found[0][1]
    parent, child = out.candidate.parent_version_hash, out.candidate.child_version_hash
    bundles = await _bundles(conn, [h for h in (parent, child) if h is not None])
    b, e = sealed.benchmark_runs.c, sealed.task_evaluations.c
    rows = await _all(
        conn,
        sa.select(b.stage, b.role, e.payload)
        .join(sealed.benchmark_runs, b.id == e.benchmark_run_id)
        .where(b.candidate_id == candidate_id)
        .order_by(b.created_at, b.id, e.task_id, e.repeat_idx),
    )
    groups: dict[tuple[str, str], list[s.GradeOut]] = defaultdict(list)
    for r in rows:
        groups[(r.stage, r.role)].append(_grade(TaskEvaluation.model_validate(r.payload)))
    return s.CandidateDetail(
        summary=out,
        changes=[] if child is None else changes(bundles[parent], bundles[child]),
        grades=[
            s.CandidateGrades(stage=EvalStage(stage), role=role, evaluations=g) for (stage, role), g in groups.items()
        ],
        promotions=await promotions(conn, core.promotions.c.candidate_id == candidate_id),
    )


async def lineage(conn: AsyncConnection, experiment_id: str | None) -> s.Lineage:
    """The version graph. For one experiment: every version it ran, proposed or pointed to, and their ancestors."""
    v, c, p = core.agent_versions.c, core.candidates.c, core.active_pointers.c
    versions = {str(r.id): r for r in await _all(conn, sa.select(core.agent_versions).order_by(v.id))}
    links = await _all(conn, sa.select(core.agent_lineage))
    by_hash = {r.content_hash: i for i, r in versions.items()}
    if experiment_id is not None:
        keep = {by_hash[h] for h in await _version_hashes(conn, experiment_id) if h in by_hash}
        parents: dict[str, list[str]] = defaultdict(list)
        for r in links:
            parents[str(r.child_version_id)].append(str(r.parent_version_id))
        todo = list(keep)
        while todo:
            for parent in parents[todo.pop()]:
                if parent not in keep:
                    keep.add(parent)
                    todo.append(parent)
        versions = {i: r for i, r in versions.items() if i in keep}
    stmt = sa.select(core.candidates).order_by(c.id)
    if experiment_id is not None:
        stmt = stmt.where(c.scope == experiment_id)
    proposed = [out for _, out in await _candidates(conn, stmt)]
    by_child = {o.candidate.child_version_hash: o for o in proposed if o.candidate.child_version_hash is not None}
    active: dict[str, list[str]] = defaultdict(list)
    for r in await _all(conn, sa.select(p.version_id, p.experiment_id).order_by(p.experiment_id)):
        active[str(r.version_id)].append(r.experiment_id)
    hidden = await blinded(conn)
    measured: dict[str, list[s.VersionResult]] = defaultdict(list)
    for eid, results in (await _results(conn, None if experiment_id is None else [experiment_id])).items():
        if eid not in hidden:
            for result in results:
                measured[result.agent_version_hash].append(
                    s.VersionResult(experiment_id=eid, generation=result.generation, success=_success(result))
                )
    nodes = []
    for i, r in versions.items():
        found = by_child.get(r.content_hash)
        nodes.append(
            s.LineageNode(
                version_hash=r.content_hash,
                origin=r.origin,
                generation=r.generation,
                created_at=r.created_at,
                active_in=active[i],
                candidate_id=None if found is None else found.candidate.candidate_id,
                candidate_status=None if found is None else found.candidate.status,
                strategy=None if found is None else found.candidate.strategy,
                description=None if found is None else found.candidate.modification_description,
                risk_level=None if found is None else found.candidate.risk_level,
                selection_gain=None if found is None or not found.comparisons else found.comparisons[-1].paired_diff,
                results=measured[r.content_hash],
            )
        )
    return s.Lineage(
        nodes=nodes,
        edges=[
            s.LineageEdge(
                parent=versions[str(r.parent_version_id)].content_hash,
                child=versions[str(r.child_version_id)].content_hash,
                relation=r.relation,
            )
            for r in links
            if str(r.parent_version_id) in versions and str(r.child_version_id) in versions
        ],
        archived=[o for o in proposed if o.candidate.child_version_hash is None],
    )


async def _version_hashes(conn: AsyncConnection, experiment_id: str) -> set[str]:
    out: set[str | None] = set()
    for tables in STORES:
        t = tables.trajectories.c
        out |= {
            r[0]
            for r in await _all(
                conn, sa.select(t.agent_version_hash).where(t.experiment_id == experiment_id).distinct()
            )
        }
    c, p = core.candidates.c, core.promotions.c
    for a, b in await _all(
        conn, sa.select(c.parent_version_hash, c.child_version_hash).where(c.scope == experiment_id)
    ):
        out |= {a, b}
    out |= {
        r[0] for r in await _all(conn, sa.select(p.to_version_hash).where(p.experiment_id == experiment_id).distinct())
    }
    return {h for h in out if h is not None}


# ------------------------------------------------------------------ experiments


def _outcomes(result: CheckpointResult) -> list[TaskOutcome]:
    return [
        TaskOutcome(task_id=e.task_id, repeat_idx=e.repeat_idx, passed=e.passed, attribution=e.attribution)
        for e in result.evaluations
    ]


def _success(result: CheckpointResult) -> MetricValue:
    return success_rate(_outcomes(result))


async def _results(conn: AsyncConnection, ids: Collection[str] | None) -> dict[str, list[CheckpointResult]]:
    """Checkpoint results by experiment, unfiltered: every caller checks :func:`blinded` before showing any."""
    r = sealed.experiment_results.c
    stmt = sa.select(r.experiment_id, r.payload).order_by(r.experiment_id, r.generation)
    if ids is not None:
        stmt = stmt.where(r.experiment_id.in_(sorted(ids)))
    out: dict[str, list[CheckpointResult]] = defaultdict(list)
    for row in await _all(conn, stmt):
        out[row.experiment_id].append(CheckpointResult.model_validate(row.payload))
    return out


def _generation(key: str) -> int | None:
    head = key.split("/", 1)[0]
    return int(head[1:]) if head[:1] == "g" and head[1:].isdigit() else None


async def experiments(conn: AsyncConnection, only: str | None = None) -> list[s.ExperimentOut]:
    """Recorded experiments, and the ids that only have trajectories (runs from before the manager existed)."""
    e, st = sealed.experiments.c, sealed.experiment_steps.c
    open_studies = await blinded(conn)
    stmt = sa.select(sealed.experiments).order_by(e.created_at.desc(), e.id)
    steps = sa.select(
        st.experiment_id, st.key, st.seq, st.created_at, st.payload["learning_usd"].astext.label("learning_usd")
    ).order_by(st.experiment_id, st.seq)
    if only is not None:
        stmt, steps = stmt.where(e.id == only), steps.where(st.experiment_id == only)
    journal: dict[str, list[Row]] = defaultdict(list)
    for r in await _all(conn, steps):
        journal[r.experiment_id].append(r)
    runs: dict[str, tuple[int, float, Any]] = {}
    for tables in STORES:
        t = tables.trajectories.c
        counted = sa.select(
            t.experiment_id,
            sa.func.count().label("n"),
            sa.func.sum(t.cost_usd).label("usd"),
            sa.func.min(t.started_at).label("first"),
        ).group_by(t.experiment_id)
        counted = counted.where(t.experiment_id == only if only is not None else t.experiment_id.is_not(None))
        for r in await _all(conn, counted):
            n, usd, first = runs.get(r.experiment_id, (0, 0.0, r.first))
            runs[r.experiment_id] = (n + r.n, usd + float(r.usd), min(first, r.first))
    out = []
    for r in await _all(conn, stmt):
        log = journal[r.id]
        seen = [g for x in log if (g := _generation(x.key)) is not None]
        spent = [float(x.learning_usd) for x in log if x.learning_usd is not None]
        n, usd, _ = runs.pop(r.id, (0, 0.0, None))
        out.append(
            s.ExperimentOut(
                experiment_id=r.id,
                recorded=True,
                name=r.name,
                arm=r.arm,
                seed=r.seed,
                study=r.plan["name"],
                study_kind=r.plan["kind"],
                plan_hash=r.plan_hash,
                created_at=r.created_at,
                completed=any(x.key == COMPLETED for x in log),
                generation=max(seen, default=None),
                generations=r.config["schedule"]["generations"],
                last_step=log[-1].key if log else None,
                last_step_at=log[-1].created_at if log else None,
                withheld=r.id in open_studies,
                learning_usd=spent[-1] if spent else None,
                runs=n,
                runs_usd=usd,
            )
        )
    for eid, (n, usd, first) in sorted(runs.items(), key=lambda x: x[1][2], reverse=True):
        out.append(
            s.ExperimentOut(
                experiment_id=eid,
                recorded=False,
                name=eid,
                arm=None,
                seed=None,
                study=None,
                study_kind=None,
                plan_hash=None,
                created_at=first,
                completed=False,
                generation=None,
                generations=None,
                last_step=None,
                last_step_at=None,
                withheld=False,
                learning_usd=None,
                runs=n,
                runs_usd=usd,
            )
        )
    return out


async def _experiment(conn: AsyncConnection, experiment_id: str) -> s.ExperimentOut:
    found = await experiments(conn, experiment_id)
    if not found:
        raise not_found("experiment", experiment_id)
    return found[0]


async def experiment(conn: AsyncConnection, experiment_id: str) -> s.ExperimentDetail:
    summary = await _experiment(conn, experiment_id)
    e, st, c = sealed.experiments.c, sealed.experiment_steps.c, core.candidates.c
    row = (await conn.execute(sa.select(e.config, e.environment).where(e.id == experiment_id))).first()
    steps = await _all(
        conn, sa.select(st.seq, st.key, st.created_at).where(st.experiment_id == experiment_id).order_by(st.seq)
    )
    waiting = await _all(
        conn,
        sa.select(c.id).where(c.scope == experiment_id, c.approval_state == ApprovalState.PENDING.value).order_by(c.id),
    )
    return s.ExperimentDetail(
        summary=summary,
        config=None if row is None else ExperimentConfig.model_validate(row.config),
        environment=None if row is None else EnvironmentManifest.model_validate(row.environment),
        steps=[s.StepOut(seq=r.seq, key=r.key, at=r.created_at) for r in steps],
        promotions=await promotions(conn, core.promotions.c.experiment_id == experiment_id),
        waiting_for_approval=[str(r.id) for r in waiting],
    )


async def experiment_results(conn: AsyncConnection, experiment_id: str) -> s.ExperimentResults:
    summary = await _experiment(conn, experiment_id)
    b, k = sealed.benchmark_runs.c, sealed.evaluation_comparisons.c
    mine = sa.select(b.id).where(b.experiment_id == experiment_id)
    compared = await _comparisons(conn, k.parent_run_id.in_(mine))
    comparisons = [c for group in compared.values() for c in group]
    if summary.withheld or not summary.recorded:
        why = WITHHELD if summary.withheld else "no graded results are stored for these runs"
        return s.ExperimentResults(
            experiment_id=experiment_id, withheld=why, checkpoints=[], learning_efficiency=[], comparisons=comparisons
        )
    results = (await _results(conn, [experiment_id])).get(experiment_id, [])
    t = sealed.sealed_trajectories.trajectories.c
    runs = {
        str(r.id): r
        for r in await _all(conn, sa.select(t.id, t.cost_usd, t.wall_ms).where(t.experiment_id == experiment_id))
    }
    checkpoints = []
    for result in results:
        used = [runs[e.trajectory_id] for e in result.evaluations if e.trajectory_id in runs]
        checkpoints.append(
            s.CheckpointOut(
                generation=result.generation,
                agent_version_hash=result.agent_version_hash,
                success=_success(result),
                learning_usd=result.learning_usd,
                test_usd=result.test_usd,
                reused_from=result.reused_from,
                ungraded=sum(e.attribution.value == "environment" for e in result.evaluations),
                mean_run_usd=sum(r.cost_usd for r in used) / len(used) if used else None,
                mean_run_ms=sum(r.wall_ms for r in used) / len(used) if used else None,
                evaluations=[_grade(e) for e in result.evaluations],
            )
        )
    p = [c.success.value for c in checkpoints]
    spent = [b.learning_usd - a.learning_usd for a, b in itertools.pairwise(checkpoints)]
    known = [x for x in p if x is not None]
    efficiency = generation_learning_efficiency(known, spent) if len(known) == len(p) and len(p) > 1 else []
    return s.ExperimentResults(
        experiment_id=experiment_id,
        withheld=None,
        checkpoints=checkpoints,
        learning_efficiency=efficiency,
        comparisons=comparisons,
    )


async def study_plans(conn: AsyncConnection) -> dict[str, StudyPlan]:
    e = sealed.experiments.c
    rows = await _all(conn, sa.select(e.plan_hash, e.plan).distinct().order_by(e.plan_hash))
    return {r.plan_hash: StudyPlan.model_validate(r.plan) for r in rows}


# ------------------------------------------------------------------ metrics


async def _counts(conn: AsyncConnection, column: sa.ColumnElement[Any]) -> dict[str, int]:
    rows = await _all(conn, sa.select(column.label("key"), sa.func.count().label("n")).group_by(column))
    return {str(r.key): r.n for r in rows}


async def metrics(conn: AsyncConnection, experiment_id: str | None) -> s.MetricsOut:
    shown = [e for e in await experiments(conn, experiment_id) if e.recorded or experiment_id is not None]
    if experiment_id is not None and not shown:
        raise not_found("experiment", experiment_id)
    results = await _results(conn, [e.experiment_id for e in shown if not e.withheld])
    c, k = core.candidates.c, sealed.evaluation_comparisons.c
    statuses: dict[str, dict[CandidateStatus, int]] = defaultdict(dict)
    for r in await _all(conn, sa.select(c.scope, c.status, sa.func.count().label("n")).group_by(c.scope, c.status)):
        statuses[str(r.scope)][CandidateStatus(r.status)] = r.n
    judged = {
        r.scope: r.n
        for r in await _all(
            conn,
            sa.select(c.scope, sa.func.count(sa.distinct(c.id)).label("n"))
            .join(sealed.evaluation_comparisons, k.candidate_id == c.id)
            .group_by(c.scope),
        )
    }
    regress = {
        r.scope: r
        for r in await _all(
            conn,
            sa.select(c.scope, sa.func.avg(k.regression_rate).label("mean"), sa.func.count().label("n"))
            .join(sealed.evaluation_comparisons, k.candidate_id == c.id)
            .where(k.decision == Decision.PROMOTE.value)
            .group_by(c.scope),
        )
    }
    out = []
    for e in shown:
        measured = results.get(e.experiment_id, [])
        first, last = (measured[0], measured[-1]) if measured else (None, None)
        gain = None
        if first is not None and last is not None and last.generation > first.generation:
            gain = learning_efficiency(heldout_generalization(_outcomes(last), _outcomes(first)), last.learning_usd)
        mine, rate = statuses.get(e.experiment_id, {}), regress.get(e.experiment_id)
        promoted = mine.get(CandidateStatus.PROMOTED, 0)
        out.append(
            s.ExperimentMetrics(
                experiment=e,
                success=None if last is None else _success(last),
                initial_success=None if first is None else _success(first),
                learning_efficiency=gain,
                candidates=mine,
                regression_rate=None
                if rate is None
                else MetricValue(name="regression_rate", value=float(rate.mean), n=rate.n),
                acceptance_rate=improvement_acceptance_rate(promoted, judged.get(e.experiment_id, 0)),
            )
        )
    return s.MetricsOut(totals=await _totals(conn), experiments=out)


async def _totals(conn: AsyncConnection) -> s.Totals:
    runs: dict[RunPurpose, int] = {}
    usd = 0.0
    for tables in STORES:
        t = tables.trajectories
        runs |= {RunPurpose(p): n for p, n in (await _counts(conn, t.c.purpose)).items()}
        usd += float((await conn.execute(sa.select(sa.func.coalesce(sa.func.sum(t.c.cost_usd), 0.0)))).scalar_one())
    approvals = await _counts(conn, core.candidates.c.approval_state)
    return s.Totals(
        trajectories=runs,
        runs_usd=usd,
        experiences=await _counts(conn, core.experiences.c.kind),
        memory_items={MemoryType(m): n for m, n in (await _counts(conn, core.memory_items.c.memory_type)).items()},
        skills={SkillValidationStatus(x): n for x, n in (await _counts(conn, core.skills.c.status)).items()},
        candidates={CandidateStatus(x): n for x, n in (await _counts(conn, core.candidates.c.status)).items()},
        pending_approvals=approvals.get(ApprovalState.PENDING.value, 0),
    )


# ------------------------------------------------------------------ learning policies


async def policy_families(conn: AsyncConnection) -> list[s.PolicyFamily]:
    p = core.learning_policies.c
    rows = await _all(conn, sa.select(core.learning_policies).order_by(p.family, p.version))
    groups: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        groups[r.family].append(r)
    return [
        s.PolicyFamily(
            family=family,
            algorithm=g[-1].algorithm,
            versions=len(g),
            rewards=sum(r.reward_id is not None for r in g),
            latest=LearningPolicyRecord.model_validate(g[-1].payload),
        )
        for family, g in sorted(groups.items(), reverse=True)
    ]


async def policy(conn: AsyncConnection, family: str) -> s.PolicyDetail:
    p, h, w = core.learning_policies.c, core.strategy_choices.c, core.verified_rewards.c
    rows = await _all(conn, sa.select(core.learning_policies).where(p.family == family).order_by(p.version))
    if not rows:
        raise not_found("learning policy", family)
    numbers = {str(r.id): r.version for r in rows}
    chosen = await _all(
        conn,
        sa.select(core.strategy_choices, w.reward, w.cost_usd, w.payload.label("issued"))
        .outerjoin(core.verified_rewards, w.choice_id == h.id)
        .where(h.experiment_id == family)
        .order_by(h.generation),
    )
    tried: dict[str, list[s.EpisodeCandidate]] = defaultdict(list)
    c = core.candidates.c
    stmt = sa.select(core.candidates).where(c.choice_id.in_([str(r.id) for r in chosen])).order_by(c.id)
    for row, out in await _candidates(conn, stmt):
        tried[row.choice_id].append(
            s.EpisodeCandidate(
                candidate_id=out.candidate.candidate_id,
                status=out.candidate.status,
                approval_state=out.candidate.approval_state,
                description=out.candidate.modification_description,
                generation_cost_usd=row.generation_cost_usd,
                decisions=[x.decision for x in out.comparisons],
            )
        )
    episodes = []
    for r in chosen:
        choice = StrategyChoice.model_validate(r.payload)
        episodes.append(
            s.Episode(
                choice_id=choice.choice_id,
                generation=choice.generation,
                arm=choice.arm,
                propensity=choice.propensity,
                arm_scores=choice.arm_scores,
                arm_propensities=dict(choice.arm_propensities),
                context=choice.context,
                policy_version=numbers[choice.learning_policy_id],
                candidates=tried[choice.choice_id],
                reward=r.reward,
                reward_components=None
                if r.issued is None
                else RewardComponents.model_validate(cast("dict[str, Any]", r.issued)["components"]),
                cost_usd=r.cost_usd,
                created_at=r.created_at,
            )
        )
    return s.PolicyDetail(
        family=family,
        versions=[
            s.PolicyVersion(
                record=LearningPolicyRecord.model_validate(r.payload), actor=r.actor, created_at=r.created_at
            )
            for r in rows
        ],
        episodes=episodes,
    )


# ------------------------------------------------------------------ live


async def live(conn: AsyncConnection) -> s.LiveState:
    hidden = await blinded(conn)
    h = _headers(hidden, TrajectoryFilter(running=True))
    rows = await _all(conn, sa.select(h).order_by(h.c.id.desc()).limit(100))
    stats = await _event_stats(conn, {str(r.id) for r in rows})
    t = sealed.sealed_trajectories.trajectories.c
    withheld = 0
    if hidden:
        count = sa.select(sa.func.count()).where(
            t.purpose == RunPurpose.TEST_EVAL.value, t.finalized.is_(False), t.experiment_id.in_(sorted(hidden))
        )
        withheld = (await conn.execute(count)).scalar_one()
    totals = await _counts(conn, core.candidates.c.approval_state)
    return s.LiveState(
        running=[
            s.LiveRun(
                trajectory_id=str(r.id),
                task_id=r.task_id,
                purpose=RunPurpose(r.purpose),
                experiment_id=r.experiment_id,
                started_at=r.started_at,
                last_event_at=stats[str(r.id)].last if str(r.id) in stats else None,
                events=stats[str(r.id)].n if str(r.id) in stats else 0,
            )
            for r in rows
        ],
        withheld_running=withheld,
        experiments=[
            s.LiveExperiment(
                experiment_id=e.experiment_id,
                generation=e.generation,
                last_step=e.last_step,
                last_step_at=e.last_step_at,
            )
            for e in await experiments(conn)
            if e.recorded and not e.completed and e.last_step is not None and e.last_step_at is not None
        ],
        pending_approvals=totals.get(ApprovalState.PENDING.value, 0),
    )
