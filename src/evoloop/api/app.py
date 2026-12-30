"""The FastAPI application (M9, ADR-029).

* Every route needs ``Authorization: Bearer <EVOLOOP_API_TOKEN>``. There is no CORS: browsers reach the API only through
  the dashboard's server.
* Reads use the evaluation login with read-only transactions. The learner's login cannot see results, and the learning
  modules cannot import this package (import-linter), so the API is no way around the seal.
* The one write is a human approval decision. It uses the operator's (owner) login, opened only for that request.
* ``/api/live`` and ``/api/trajectories/{id}/stream`` are server-sent events: they poll the database and send changes.
"""

from __future__ import annotations

import asyncio
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from http import HTTPStatus
from typing import Annotated, Any

from fastapi import APIRouter, Depends, FastAPI, Path, Query, Request
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine
from starlette.exceptions import HTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from evoloop.api import files, problems, queries
from evoloop.api import schemas as s
from evoloop.api.problems import ApiError, not_found
from evoloop.api.settings import ApiSettings
from evoloop.contracts.enums import (
    ApprovalState,
    Attribution,
    CandidateStatus,
    ExperienceKind,
    FailureCategory,
    HypothesisStatus,
    MemoryStatus,
    MemoryType,
    RunOutcome,
    RunPurpose,
    SkillValidationStatus,
    StrategyArm,
)
from evoloop.contracts.ids import ContentHash, Identifier
from evoloop.evolution.archive import ApprovalQueue, ArchiveError
from evoloop.trajectory.artifacts import LocalArtifactStore

MAX_TEXT = 400_000
HEARTBEAT_SECONDS = 15.0
UUID_PATTERN = r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"

Id = Annotated[str, Path(pattern=UUID_PATTERN)]
IdFilter = Annotated[str | None, Query(pattern=UUID_PATTERN)]
After = Annotated[str | None, Query(pattern=UUID_PATTERN, description="next_cursor of the previous page")]
Limit = Annotated[int, Query(ge=1, le=200)]
Name = Annotated[Identifier | None, Query()]
bearer = HTTPBearer(auto_error=False)


class _NoStore:
    """Security headers on every response: research records are not cached and never interpreted as a page."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def add(message: Message) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = [
                    *message.get("headers", []),
                    (b"cache-control", b"no-store"),
                    (b"x-content-type-options", b"nosniff"),
                ]
            await send(message)

        await self.app(scope, receive, add if scope["type"] == "http" else send)


async def _authenticate(
    request: Request, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]
) -> None:
    settings: ApiSettings = request.app.state.settings
    given = b"" if credentials is None else credentials.credentials.encode()
    if not secrets.compare_digest(given, settings.token.get_secret_value().encode()):
        raise HTTPException(401, "a valid bearer token is required", {"WWW-Authenticate": "Bearer"})


async def _connection(request: Request) -> AsyncIterator[AsyncConnection]:
    reader: AsyncEngine = request.app.state.reader
    async with reader.connect() as conn:
        yield conn


def _settings(request: Request) -> ApiSettings:
    settings: ApiSettings = request.app.state.settings
    return settings


Db = Annotated[AsyncConnection, Depends(_connection)]
Settings = Annotated[ApiSettings, Depends(_settings)]
MISSING = problems.responses(HTTPStatus.NOT_FOUND)
BLINDED = problems.responses(HTTPStatus.NOT_FOUND, HTTPStatus.FORBIDDEN)
router = APIRouter(
    prefix="/api",
    dependencies=[Depends(_authenticate)],
    responses=problems.responses(HTTPStatus.UNAUTHORIZED, HTTPStatus.UNPROCESSABLE_ENTITY),
)


@router.get("/session")
async def session(request: Request) -> s.Session:
    """Check a token."""
    return s.Session(approvals=request.app.state.operator is not None)


# ------------------------------------------------------------------ benchmarks and tasks


@router.get("/benchmarks")
async def list_benchmarks(settings: Settings) -> list[s.BenchmarkOut]:
    return await asyncio.to_thread(files.benchmarks, settings.benchmarks)


@router.get("/tasks")
async def list_tasks(
    settings: Settings,
    benchmark: Name = None,
    repository: Name = None,
    family: Name = None,
    after: Annotated[Identifier | None, Query(description="next_cursor of the previous page")] = None,
    limit: Limit = 50,
) -> s.Page[s.TaskOut]:
    """Public task specs, by task id. Hidden tests and reference solutions are not part of them."""
    found = [
        t
        for t in await asyncio.to_thread(files.tasks, settings.benchmarks)
        if benchmark in (None, t.spec.benchmark)
        and repository in (None, t.spec.repository.name)
        and family in (None, t.spec.family)
        and (after is None or t.spec.task_id > after)
    ]
    more = len(found) > limit
    return s.Page(items=found[:limit], next_cursor=found[limit - 1].spec.task_id if more else None)


# ------------------------------------------------------------------ trajectories


@router.get("/trajectories")
async def list_trajectories(
    conn: Db,
    purpose: RunPurpose | None = None,
    outcome: RunOutcome | None = None,
    task_id: Name = None,
    experiment_id: Name = None,
    agent_version: Annotated[ContentHash | None, Query()] = None,
    running: bool | None = None,
    after: After = None,
    limit: Limit = 50,
) -> s.Page[s.TrajectoryOut]:
    where = queries.TrajectoryFilter(purpose, outcome, task_id, experiment_id, agent_version, running)
    return await queries.trajectories(conn, where, after, limit)


@router.get("/trajectories/{trajectory_id}", responses=BLINDED)
async def get_trajectory(conn: Db, trajectory_id: Id) -> s.TrajectoryDetail:
    return await queries.trajectory(conn, trajectory_id)


@router.get("/trajectories/{trajectory_id}/events", responses=BLINDED)
async def list_events(
    conn: Db,
    trajectory_id: Id,
    after_seq: Annotated[int, Query(ge=-1, le=1_000_000)] = -1,
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
) -> s.EventPage:
    found, _ = await queries.events(conn, trajectory_id, after_seq, limit + 1)
    return s.EventPage(items=found[:limit], next_seq=found[limit - 1].seq if len(found) > limit else None)


@router.get("/trajectories/{trajectory_id}/artifacts/{ref}", responses=BLINDED)
async def get_artifact(
    conn: Db, settings: Settings, trajectory_id: Id, ref: Annotated[ContentHash, Path()]
) -> s.ArtifactOut:
    """Text of a blob that this run refers to (tool output, a diff, the final patch)."""
    record = await queries.artifact_record(conn, trajectory_id, ref)
    try:
        data = await asyncio.to_thread(LocalArtifactStore(settings.artifacts).get, ref)
    except (OSError, LookupError, ValueError):
        raise ApiError(HTTPStatus.NOT_FOUND, f"the blob of {ref} is not in this server's artifact store") from None
    return s.ArtifactOut(
        ref=ref,
        media_type=record.media_type,
        size=record.size,
        truncated=len(data) > MAX_TEXT,
        text=data[:MAX_TEXT].decode("utf-8", errors="replace"),
    )


# ------------------------------------------------------------------ experiences and memory


@router.get("/experiences")
async def list_experiences(
    conn: Db,
    kind: ExperienceKind | None = None,
    category: FailureCategory | None = None,
    attribution: Attribution | None = None,
    status: HypothesisStatus | None = None,
    experiment_id: Name = None,
    trajectory_id: IdFilter = None,
    cluster_id: IdFilter = None,
    after: After = None,
    limit: Limit = 50,
) -> s.Page[s.ExperienceOut]:
    filters = {
        "kind": kind,
        "category": category,
        "attribution": attribution,
        "status": status,
        "experiment_id": experiment_id,
        "trajectory_id": trajectory_id,
        "cluster_id": cluster_id,
    }
    return await queries.experiences(conn, filters, after, limit)


@router.get("/experiences/clusters")
async def list_clusters(conn: Db, experiment_id: Name = None) -> list[s.ClusterOut]:
    """Recurring failures, most frequent first."""
    return await queries.clusters(conn, experiment_id)


@router.get("/memory")
async def list_memory(
    conn: Db,
    memory_type: MemoryType | None = None,
    status: MemoryStatus | None = None,
    scope: Name = None,
    after: After = None,
    limit: Limit = 50,
) -> s.Page[s.MemoryOut]:
    return await queries.memory(conn, {"memory_type": memory_type, "status": status, "scope": scope}, after, limit)


@router.get("/memory/summary")
async def memory_summary(conn: Db) -> list[s.MemorySummary]:
    return await queries.memory_summary(conn)


@router.get("/memory/graph")
async def memory_graph(conn: Db, scope: Name = None) -> s.Graph:
    """Knowledge relationships: what each item was derived from."""
    return await queries.knowledge_graph(conn, scope)


@router.get("/skills")
async def list_skills(
    conn: Db,
    status: SkillValidationStatus | None = None,
    scope: Name = None,
    after: After = None,
    limit: Limit = 50,
) -> s.Page[s.SkillOut]:
    return await queries.skills(conn, status, scope, after, limit)


# ------------------------------------------------------------------ agents and evolution


@router.get("/agents")
async def list_agents(conn: Db, after: After = None, limit: Limit = 50) -> s.Page[s.AgentOut]:
    return await queries.agents(conn, after, limit)


@router.get("/agents/{agent_id}/versions", responses=MISSING)
async def agent_versions(conn: Db, agent_id: Id) -> list[s.PromotionOut]:
    """The versions this agent has had: every pointer move and refusal, oldest first."""
    return await queries.agent_history(conn, agent_id)


@router.get("/versions/{version_hash}", responses=MISSING)
async def get_version(conn: Db, version_hash: Annotated[ContentHash, Path()]) -> s.VersionOut:
    return await queries.version(conn, version_hash)


@router.get("/evolution/lineage")
async def get_lineage(conn: Db, experiment_id: Name = None) -> s.Lineage:
    return await queries.lineage(conn, experiment_id)


@router.get("/evolution/candidates")
async def list_candidates(
    conn: Db,
    status: CandidateStatus | None = None,
    approval_state: ApprovalState | None = None,
    strategy: StrategyArm | None = None,
    experiment_id: Name = None,
    after: After = None,
    limit: Limit = 50,
) -> s.Page[s.CandidateOut]:
    filters = {"status": status, "approval_state": approval_state, "strategy": strategy, "scope": experiment_id}
    return await queries.candidates(conn, filters, after, limit)


@router.get("/evolution/candidates/{candidate_id}", responses=MISSING)
async def get_candidate(conn: Db, candidate_id: Id) -> s.CandidateDetail:
    return await queries.candidate(conn, candidate_id)


@router.post(
    "/evolution/candidates/{candidate_id}/decision",
    responses=problems.responses(HTTPStatus.NOT_FOUND, HTTPStatus.CONFLICT, HTTPStatus.SERVICE_UNAVAILABLE),
)
async def decide(request: Request, candidate_id: Id, decision: s.ApprovalDecision) -> s.CandidateDetail:
    """Approve or deny a high-risk candidate. Approval only lets it be evaluated; the promotion gate still decides."""
    reader: AsyncEngine = request.app.state.reader
    operator: Callable[[], AsyncEngine] | None = request.app.state.operator
    async with reader.connect() as conn:
        await queries.candidate(conn, candidate_id)  # 404 if there is no such candidate
    if operator is None:
        raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "this server has no operator login, so it cannot decide")
    engine = operator()
    try:
        await ApprovalQueue(engine).decide(candidate_id, approve=decision.approve, note=decision.note)
    except ArchiveError as exc:
        raise ApiError(HTTPStatus.CONFLICT, str(exc)) from exc
    finally:
        await engine.dispose()
    async with reader.connect() as conn:
        return await queries.candidate(conn, candidate_id)


@router.get("/learning-policies")
async def list_policies(conn: Db) -> list[s.PolicyFamily]:
    return await queries.policy_families(conn)


@router.get("/learning-policies/{family}", responses=MISSING)
async def get_policy(conn: Db, family: Annotated[Identifier, Path()]) -> s.PolicyDetail:
    """Every version of an experiment's policy and every strategy choice with its verified reward."""
    return await queries.policy(conn, family)


# ------------------------------------------------------------------ experiments, studies, metrics


@router.get("/experiments")
async def list_experiments(conn: Db) -> list[s.ExperimentOut]:
    return await queries.experiments(conn)


@router.get("/experiments/{experiment_id}", responses=MISSING)
async def get_experiment(conn: Db, experiment_id: Annotated[Identifier, Path()]) -> s.ExperimentDetail:
    return await queries.experiment(conn, experiment_id)


@router.get("/experiments/{experiment_id}/results", responses=MISSING)
async def get_results(conn: Db, experiment_id: Annotated[Identifier, Path()]) -> s.ExperimentResults:
    """Held-out results per checkpoint; withheld (with the reason) while the study has unfinished runs."""
    return await queries.experiment_results(conn, experiment_id)


@router.get("/studies")
async def list_studies(conn: Db, settings: Settings) -> list[s.StudyOut]:
    known, plans = await queries.studies(conn), await queries.study_plans(conn)
    found = await asyncio.to_thread(files.reports, settings.reports)
    out = [
        s.StudyOut(
            plan_hash=h,
            plan=plans[h],
            name=study.name,
            kind=study.kind,
            experiments=list(study.experiments),
            completed=len(study.completed),
            planned=study.planned,
            report=h in found and not study.open,
        )
        for h, study in known.items()
    ]
    for h, report in found.items():
        if h not in known:  # a report made from bundles of another machine
            runs = report.report["runs"]
            out.append(
                s.StudyOut(
                    plan_hash=h,
                    plan=None,
                    name=str(report.report["study"]),
                    kind=str(report.report["kind"]),
                    experiments=[str(r["experiment_id"]) for r in runs],
                    completed=len(runs),
                    planned=len(runs) + len(report.report["missing_runs"]),
                    report=True,
                )
            )
    return out


@router.get("/studies/{plan_hash}/report", responses=BLINDED)
async def get_report(conn: Db, settings: Settings, plan_hash: Annotated[ContentHash, Path()]) -> s.StudyReport:
    """The study report as ``evoloop experiment report`` wrote it. The API computes no statistics of its own."""
    study = (await queries.studies(conn)).get(plan_hash)
    if study is not None and study.open:
        raise ApiError(HTTPStatus.FORBIDDEN, queries.WITHHELD)
    report = (await asyncio.to_thread(files.reports, settings.reports)).get(plan_hash)
    if report is None:
        raise not_found("report of study", plan_hash)
    return report


@router.get("/metrics", responses=MISSING)
async def get_metrics(conn: Db, experiment_id: Name = None) -> s.MetricsOut:
    return await queries.metrics(conn, experiment_id)


# ------------------------------------------------------------------ live streams

Poll = Callable[[AsyncConnection], Awaitable[tuple[list[str], bool]]]


def _message(event: str, data: str, key: int | None = None) -> str:
    return (f"id: {key}\n" if key is not None else "") + f"event: {event}\ndata: {data}\n\n"


async def _follow(engine: AsyncEngine, poll: Poll, seconds: float) -> AsyncIterator[str]:
    """Messages from ``poll`` until it says it is done. Each poll takes a connection only briefly."""
    quiet = 0.0
    while True:
        async with engine.connect() as conn:
            messages, done = await poll(conn)
        for message in messages:
            yield message
        if done:
            return
        quiet = 0.0 if messages else quiet + seconds
        if quiet >= HEARTBEAT_SECONDS:
            quiet = 0.0
            yield ": still here\n\n"
        await asyncio.sleep(seconds)


def _stream(body: AsyncIterator[str]) -> StreamingResponse:
    return StreamingResponse(body, media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})


EVENT_STREAM: dict[int | str, dict[str, Any]] = {200: {"content": {"text/event-stream": {}}}}


@router.get("/live/state")
async def live_state(conn: Db) -> s.LiveState:
    """What is running now."""
    return await queries.live(conn)


@router.get("/live", response_class=StreamingResponse, responses=EVENT_STREAM)
async def live(request: Request, settings: Settings) -> StreamingResponse:
    """``state`` events: a ``LiveState`` now and whenever it changes."""
    last = ""

    async def poll(conn: AsyncConnection) -> tuple[list[str], bool]:
        nonlocal last
        state = (await queries.live(conn)).model_dump_json()
        if state == last:
            return [], False
        last = state
        return [_message("state", state)], False

    return _stream(_follow(request.app.state.reader, poll, settings.poll_seconds))


@router.get("/trajectories/{trajectory_id}/stream", response_class=StreamingResponse, responses=EVENT_STREAM | BLINDED)
async def stream_trajectory(
    request: Request,
    settings: Settings,
    trajectory_id: Id,
    after_seq: Annotated[int, Query(ge=-1, le=1_000_000)] = -1,
) -> StreamingResponse:
    """``trajectory_event`` for each event after ``after_seq``, then ``end`` once the run is finished."""
    reader: AsyncEngine = request.app.state.reader
    async with reader.connect() as conn:  # refuse before the stream starts, with a proper status
        await queries.trajectory(conn, trajectory_id)
    resume = request.headers.get("last-event-id", "")
    seen = int(resume) if resume.isascii() and resume.isdigit() and len(resume) < 8 else after_seq

    async def poll(conn: AsyncConnection) -> tuple[list[str], bool]:
        nonlocal seen
        found, finished = await queries.events(conn, trajectory_id, seen, 500)
        out = [_message("trajectory_event", e.model_dump_json(), e.seq) for e in found]
        if found:
            seen = found[-1].seq
        done = finished and len(found) < 500
        return [*out, _message("end", "{}")] if done else out, done

    return _stream(_follow(reader, poll, settings.poll_seconds))


# ------------------------------------------------------------------ application


def create_app(
    settings: ApiSettings, reader: AsyncEngine, operator: Callable[[], AsyncEngine] | None = None
) -> FastAPI:
    """``reader`` is connected as the evaluation role, read-only. ``operator`` opens an engine with the owner's login
    for one approval decision; without it the approval route answers 503."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield
        await reader.dispose()

    app = FastAPI(title="EvoLoop API", version="1", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings, app.state.reader, app.state.operator = settings, reader, operator
    problems.install(app)
    app.include_router(router)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.allowed_hosts))
    app.add_middleware(_NoStore)
    return app
