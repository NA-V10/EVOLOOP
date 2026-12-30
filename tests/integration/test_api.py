"""M9: the REST API over a scripted study (tests/study_support.py) with two planned runs. The API is asked once while
only B4 is finished (its test results must be withheld) and again when both are."""

from __future__ import annotations

import asyncio
import json
import secrets
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
import sqlalchemy as sa
import uvicorn
from fastapi import FastAPI
from fastapi.routing import APIRoute
from sqlalchemy.exc import DBAPIError

from evoloop.contracts.enums import RunPurpose
from evoloop.contracts.ids import new_id
from evoloop.db.engine import make_engine
from evoloop.db.sealed_tables import sealed_trajectories
from evoloop.db.settings import DbSettings
from evoloop.experiments.manager import ApprovalRequiredError
from evoloop.trajectory.artifacts import LocalArtifactStore
from evoloop.trajectory.store import TrajectoryStore
from tests.api_support import AUTH, client, crawl, make_app, ok
from tests.db_samples import register_basics, sample_trajectory, tracking_store
from tests.pg_support import PREFIX, _admin, owner_settings, requires_postgres
from tests.study_support import ScriptedImprover, Study, run_fixed_arm, study_config, with_study, write_report

pytestmark = requires_postgres

B0, B4 = "scripted.b0-s3", "scripted.b4-s3"
HIDDEN = "SECRET-HIDDEN-TEST-OUTPUT"


@dataclass
class World:
    db: DbSettings
    tmp: Path
    early: dict[str, str] = field(default_factory=dict)
    """Every GET answer while the study had an unfinished run."""
    early_direct: dict[str, tuple[int, str]] = field(default_factory=dict)
    late: dict[str, str] = field(default_factory=dict)
    test_runs: list[str] = field(default_factory=list)
    """Test trajectories of B4."""

    def call[T](self, body: Callable[[httpx.AsyncClient], Awaitable[T]], **options: Any) -> T:
        async def main() -> T:
            async with client(make_app(self.db, self.tmp, **options)) as c:
                return await body(c)

        return asyncio.run(main())

    def get(self, path: str, **params: Any) -> Any:
        return self.call(lambda c: ok(c, path, **params))

    def status(self, path: str) -> tuple[int, Any]:
        async def body(c: httpx.AsyncClient) -> tuple[int, Any]:
            r = await c.get(f"/api{path}")
            return r.status_code, r.json()

        return self.call(body)


async def _column(db: DbSettings, sql: str) -> list[Any]:
    engine = make_engine(db)
    try:
        async with engine.connect() as conn:
            return list((await conn.execute(sa.text(sql))).scalars())
    finally:
        await engine.dispose()


@pytest.fixture(scope="module")
def world(pg_template: str, tmp_path_factory: pytest.TempPathFactory) -> Iterator[World]:
    settings = owner_settings()
    assert settings is not None
    name = f"{PREFIX}{secrets.token_hex(6)}"
    asyncio.run(_admin(f"CREATE DATABASE {name} TEMPLATE {pg_template}"))
    w = World(settings.with_database(name), tmp_path_factory.mktemp("api"))
    configs = [study_config("B0"), study_config("B4")]

    async def body(s: Study) -> None:
        await s.run(*configs, only=["b4-s3"])
        sql = "SELECT id::text FROM sealed.trajectories WHERE purpose = 'test_eval' ORDER BY id"
        w.test_runs = await _column(w.db, sql)
        patch = "SELECT final_patch_ref FROM sealed.trajectories WHERE purpose = 'test_eval' ORDER BY id LIMIT 1"
        (ref,) = await _column(w.db, patch)
        async with client(make_app(w.db, w.tmp)) as c:
            w.early = await crawl(c)
            run = w.test_runs[0]
            for path in (f"/{run}", f"/{run}/events", f"/{run}/stream", f"/{run}/artifacts/{ref}"):
                r = await c.get(f"/api/trajectories{path}")
                w.early_direct[path.split("/")[2] if path.count("/") > 1 else "header"] = (r.status_code, r.text)
        await s.run(*configs)
        await write_report(w.db, w.tmp, [B0, B4])
        async with client(make_app(w.db, w.tmp)) as c:
            w.late = await crawl(c)

    try:
        asyncio.run(with_study(w.db, w.tmp, body))
        yield w
    finally:
        asyncio.run(_admin(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)"))


# ---------------------------------------------------------------------------------------------- access


def test_every_route_needs_the_token(world: World) -> None:
    app = make_app(world.db, world.tmp)
    routes = [(m, r.path) for r in _routes(app) for m in sorted(r.methods or ())]
    assert len(routes) >= 28 and ("POST", "/api/evolution/candidates/{candidate_id}/decision") in routes

    async def main() -> None:
        for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic " + AUTH["Authorization"][7:]}):
            async with client(app, headers) as c:
                for method, path in routes:
                    r = await c.request(method, path)
                    assert r.status_code == 401, (method, path, r.status_code)
                    assert r.headers["content-type"] == "application/problem+json"

    asyncio.run(main())


def _routes(app: FastAPI) -> list[APIRoute]:
    from evoloop.api.app import router

    assert not app.openapi_url
    return [r for r in router.routes if isinstance(r, APIRoute)]


def test_a_foreign_host_name_is_refused_and_nothing_is_cached(world: World) -> None:
    async def body(c: httpx.AsyncClient) -> tuple[int, httpx.Response]:
        rebound = await c.get("/api/session", headers={"Host": "attacker.example"})
        return rebound.status_code, await c.get("/api/session")

    rebound, session = world.call(body)
    assert rebound == 400 and session.json() == {"approvals": True}
    assert session.headers["cache-control"] == "no-store" and session.headers["x-content-type-options"] == "nosniff"


def test_the_read_side_cannot_write(world: World) -> None:
    async def body() -> None:
        engine = make_app(world.db, world.tmp).state.reader
        try:
            with pytest.raises(DBAPIError) as info:  # the evaluation role may insert here; this connection may not
                async with engine.begin() as conn:
                    await conn.execute(
                        sa.text("INSERT INTO sealed.experiment_steps VALUES (:e, 'x', 9999, '{}', now())"), {"e": B0}
                    )
            assert getattr(info.value.orig, "sqlstate", None) == "25006"  # read_only_sql_transaction
        finally:
            await engine.dispose()

    asyncio.run(body())


# ---------------------------------------------------------------------------------------------- blinding


def test_test_results_are_withheld_until_the_whole_study_is_complete(world: World) -> None:
    assert len(world.test_runs) >= 4
    for path, text in world.early.items():
        assert not any(run in text for run in world.test_runs), f"{path} names a test run of an open study"
    assert {k: v[0] for k, v in world.early_direct.items()} == dict.fromkeys(
        ("header", "events", "stream", "artifacts"), 403
    )
    assert all("withheld" in body for _, body in world.early_direct.values())
    results = json.loads(world.early[f"/experiments/{B4}/results"])
    assert results["checkpoints"] == [] and results["learning_efficiency"] == [] and "withheld" in results["withheld"]
    assert len(results["comparisons"]) >= 2  # selection evidence decides promotions and is not blinded
    (summary,) = json.loads(world.early["/experiments"])
    assert summary["completed"] and summary["withheld"]
    (metrics,) = json.loads(world.early["/metrics"])["experiments"]
    assert metrics["success"] is None and metrics["learning_efficiency"] is None
    assert all(n["results"] == [] for n in json.loads(world.early["/evolution/lineage"])["nodes"])
    (study,) = json.loads(world.early["/studies"])
    assert (study["completed"], study["planned"], study["report"]) == (1, 2, False)


def test_a_complete_study_shows_its_results(world: World) -> None:
    results = json.loads(world.late[f"/experiments/{B4}/results"])
    assert results["withheld"] is None
    assert [c["success"]["value"] for c in results["checkpoints"]] == [0.5, 0.75, 1.0]
    assert results["checkpoints"][0]["learning_usd"] == 0.0
    assert all(len(c["evaluations"]) == 4 for c in results["checkpoints"])
    listed = "".join(text for path, text in world.late.items() if path.startswith("/trajectories?"))
    assert all(run in listed for run in world.test_runs)
    for run in world.test_runs:
        assert json.loads(world.late[f"/trajectories/{run}"])["grade"] is not None
    metrics = {m["experiment"]["experiment_id"]: m for m in json.loads(world.late["/metrics"])["experiments"]}
    assert metrics[B4]["success"]["value"] == 1.0 and metrics[B4]["initial_success"]["value"] == 0.5
    assert metrics[B4]["learning_efficiency"]["value"] > 0
    assert metrics[B4]["candidates"] == {"promoted": 1, "rejected": 1}
    assert metrics[B0]["learning_efficiency"]["value"] is None  # B0 spends nothing on learning: undefined, not zero
    study = json.loads(world.late["/studies"])[0]
    report = json.loads(world.late[f"/studies/{study['plan_hash']}/report"])
    assert report["report"]["format"] == "study-report/1" and report["report"]["missing_runs"] == []


def test_hidden_test_output_is_never_served(world: World) -> None:
    for path, text in (world.early | world.late).items():
        assert HIDDEN not in text and "evidence_ref" not in text, path

    # not even when its hash is known: no run refers to it
    refs = asyncio.run(_column(world.db, "SELECT DISTINCT payload->>'evidence_ref' FROM sealed.task_evaluations"))
    refs = [r for r in refs if r]
    assert refs and HIDDEN in LocalArtifactStore(world.tmp / "artifacts").get(refs[0]).decode()
    run = world.test_runs[0]
    status, problem = world.status(f"/trajectories/{run}/artifacts/{refs[0]}")
    assert status == 404 and HIDDEN not in json.dumps(problem)


# ---------------------------------------------------------------------------------------------- records


def test_pages_cover_every_record_once(world: World) -> None:
    async def body(c: httpx.AsyncClient) -> list[str]:
        ids: list[str] = []
        cursor: dict[str, str] = {}
        while True:
            page = await ok(c, "/trajectories", limit=7, **cursor)
            ids += [t["trajectory_id"] for t in page["items"]]
            if page["next_cursor"] is None:
                return ids
            assert len(page["items"]) == 7
            cursor = {"after": page["next_cursor"]}

    ids = world.call(body)
    stored = asyncio.run(
        _column(world.db, "SELECT id::text FROM core.trajectories UNION ALL SELECT id::text FROM sealed.trajectories")
    )
    assert ids == sorted(stored, reverse=True)


def test_filters_select_what_they_say(world: World) -> None:
    async def body(c: httpx.AsyncClient) -> None:
        train = (await ok(c, "/trajectories", purpose="train", experiment_id=B4, limit=200))["items"]
        assert len(train) == 8 and {(t["purpose"], t["experiment_id"]) for t in train} == {("train", B4)}
        one = (await ok(c, "/trajectories", task_id="sel-1", purpose="selection_eval"))["items"]
        assert one and {t["task_id"] for t in one} == {"sel-1"} and all(t["passed"] is not None for t in one)
        assert (await ok(c, "/trajectories", running=True))["items"] == []
        semantic = (await ok(c, "/memory", memory_type="semantic", scope=B4))["items"]
        assert all(m["item"]["memory_type"] == "semantic" and m["scope"] == B4 for m in semantic)
        assert (await ok(c, "/memory", scope=B0))["items"] == []
        rejected = (await ok(c, "/evolution/candidates", status="rejected"))["items"]
        assert [x["candidate"]["status"] for x in rejected] == ["rejected"]
        hard = (await ok(c, "/tasks", benchmark="evobench-hard", repository="weft", limit=200))["items"]
        assert len(hard) == 4 and all(t["splits"]["draft"] in ("train", "trial") for t in hard)

    world.call(body)


def test_a_candidate_comes_with_its_evidence(world: World) -> None:
    (row,) = world.get("/evolution/candidates", status="promoted")["items"]
    detail = json.loads(world.late[f"/evolution/candidates/{row['candidate']['candidate_id']}"])
    assert [c["path"] for c in detail["changes"]] == ["/instructions/system"]
    assert [c["decision"] for c in detail["summary"]["comparisons"]] == ["continue", "promote"]
    assert {(g["stage"], g["role"]) for g in detail["grades"]} == {
        (stage, role) for stage in ("screen", "confirm") for role in ("parent", "child")
    }
    assert [p["kind"] for p in detail["promotions"]] == ["promote"]
    assert row["generation"] == 2


def test_the_lineage_names_every_version_and_what_it_scored(world: World) -> None:
    graph = json.loads(world.late[f"/evolution/lineage?experiment_id={B4}"])
    nodes = {n["version_hash"]: n for n in graph["nodes"]}
    assert all(e["parent"] in nodes and e["child"] in nodes for e in graph["edges"])
    promoted = next(n for n in nodes.values() if n["candidate_status"] == "promoted")
    assert promoted["active_in"] == [B4] and promoted["strategy"] == "planning_policy"
    assert promoted["selection_gain"] > 0
    assert [r["success"]["value"] for r in promoted["results"] if r["experiment_id"] == B4] == [1.0]
    rejected = next(n for n in nodes.values() if n["candidate_status"] == "rejected")
    assert rejected["active_in"] == [] and rejected["results"] == [] and rejected["selection_gain"] < 0


def test_the_policy_shows_choices_with_their_verified_rewards(world: World) -> None:
    detail = json.loads(world.late[f"/learning-policies/{B4}"])
    first, second = detail["episodes"]
    assert (first["arm"], first["reward"]) == ("semantic_consolidation", -1.0) and second["reward"] > 0
    assert first["reward_components"]["clipped"] == -1.0
    assert len(first["context"]["names"]) == len(first["context"]["values"]) > 5
    assert sum(second["arm_propensities"].values()) == pytest.approx(1.0)
    assert [v["record"]["kind"] for v in detail["versions"]] == ["initial", "update", "update"]
    assert [e["policy_version"] for e in detail["episodes"]] == [1, 2]
    assert [c["decisions"] for e in detail["episodes"] for c in e["candidates"]][1] == ["continue", "promote"]


def test_the_knowledge_graph_leads_from_items_to_their_sources(world: World) -> None:
    graph = json.loads(world.late["/memory/graph"])
    ids = {n["id"] for n in graph["nodes"]}
    assert graph["edges"] and all(e["source"] in ids and e["target"] in ids for e in graph["edges"])
    assert {"episodic", "trajectory"} <= {n["kind"] for n in graph["nodes"]}


@pytest.mark.parametrize(
    ("path", "status"),
    [
        ("/trajectories/not-an-id", 422),
        ("/trajectories?limit=0", 422),
        ("/trajectories?limit=201", 422),
        ("/trajectories?purpose=secret", 422),
        (f"/trajectories/{new_id()}", 404),
        (f"/evolution/candidates/{new_id()}", 404),
        (f"/agents/{new_id()}/versions", 404),
        (f"/versions/sha256:{'0' * 64}", 404),
        (f"/studies/sha256:{'0' * 64}/report", 404),
        ("/experiments/none", 404),
        ("/experiments/none/results", 404),
        ("/learning-policies/none", 404),
        ("/metrics?experiment_id=none", 404),
        ("/nothing", 404),
    ],
)
def test_errors_are_problem_documents(world: World, path: str, status: int) -> None:
    got, problem = world.status(path)
    assert got == status == problem["status"] and problem["title"] and problem["detail"]
    assert problem["instance"] == f"/api{path.split('?')[0]}"


def test_an_unexpected_error_tells_the_client_nothing(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    async def broken(*_: Any) -> Any:
        raise RuntimeError("password=hunter2")

    monkeypatch.setattr("evoloop.api.queries.metrics", broken)
    status, problem = world.status("/metrics")
    assert status == 500 and "hunter2" not in json.dumps(problem)


def test_training_and_trial_runs_say_whether_they_passed(world: World) -> None:
    train = world.get("/trajectories", experiment_id=B4, purpose="train", limit=100)["items"]
    assert len(train) == 8
    # generation 1: a plain agent passes even tasks; generation 2: with its skill also train-1
    assert sorted((t["task_id"], t["passed"]) for t in train) == [
        ("train-0", True),
        ("train-0", True),
        ("train-1", False),
        ("train-1", True),
        ("train-2", True),
        ("train-2", True),
        ("train-3", False),
        ("train-3", False),
    ]
    trials = world.get("/trajectories", experiment_id=B4, purpose="skill_trial", limit=100)["items"]
    assert trials and {t["passed"] for t in trials} == {True, False}
    detail = world.get(f"/trajectories/{train[0]['trajectory_id']}")
    assert detail["header"]["passed"] is train[0]["passed"] and detail["grade"] is None


# ---------------------------------------------------------------------------------------------- approvals


@pytest.mark.parametrize("approve", [True, False])
def test_a_decision_through_the_api_lets_the_stopped_experiment_go_on(
    pg_db: DbSettings, tmp_path: Path, approve: bool
) -> None:

    async def body(s: Study) -> None:
        s.improver = ScriptedImprover(ask=True)
        with pytest.raises(ApprovalRequiredError) as info:
            await run_fixed_arm(s, "tool_policy")
        (candidate_id,) = info.value.candidate_ids
        url = f"/api/evolution/candidates/{candidate_id}/decision"
        async with client(make_app(pg_db, tmp_path)) as c:
            assert (await ok(c, f"/experiments/{B4}"))["waiting_for_approval"] == [candidate_id]
            (waiting,) = (await ok(c, "/evolution/candidates", approval_state="pending"))["items"]
            assert waiting["candidate"]["risk_level"] == "high"
            for bad in ({"approve": True}, {"approve": True, "note": "  "}, {"approve": True, "note": "x", "by": "me"}):
                assert (await c.post(url, json=bad)).status_code == 422
            done = await c.post(url, json={"approve": approve, "note": " reviewed the diff "})
            assert done.status_code == 200, done.text
            candidate = done.json()["summary"]
            assert candidate["candidate"]["approval_state"] == ("approved" if approve else "denied")
            assert candidate["candidate"]["status"] == ("proposed" if approve else "rejected")
            assert candidate["approval_note"] == "reviewed the diff"
            again = await c.post(url, json={"approve": not approve, "note": "changed my mind"})
            assert again.status_code == 409  # a decision is final
            missing = f"/api/evolution/candidates/{new_id()}/decision"
            assert (await c.post(missing, json={"approve": True, "note": "x"})).status_code == 404
        await run_fixed_arm(s, "tool_policy")  # the same command again
        async with client(make_app(pg_db, tmp_path)) as c:
            detail = await ok(c, f"/evolution/candidates/{candidate_id}")
            assert bool(detail["grades"]) is approve  # approval allows an evaluation; a denial prevents it
            assert (await ok(c, f"/experiments/{B4}"))["summary"]["completed"]
        audited = "SELECT count(*) FROM audit.audit_log WHERE entity_id = '%s' AND actor <> 'evoloop_eval'"
        assert (await _column(pg_db, audited % candidate_id))[0] >= 1

    asyncio.run(with_study(pg_db, tmp_path, body))


def test_without_the_operator_login_nothing_can_be_decided(world: World) -> None:
    (row,) = world.get("/evolution/candidates", status="promoted")["items"]

    async def body(c: httpx.AsyncClient) -> tuple[Any, int]:
        url = f"/api/evolution/candidates/{row['candidate']['candidate_id']}/decision"
        return (await ok(c, "/session")), (await c.post(url, json={"approve": True, "note": "x"})).status_code

    assert world.call(body, operator=False) == ({"approvals": False}, 503)


# ---------------------------------------------------------------------------------------------- live


async def _messages(response: httpx.Response) -> Any:
    event = ""
    async for line in response.aiter_lines():
        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: "):
            yield event, json.loads(line[6:])


def test_a_finished_run_streams_its_events_and_ends(world: World) -> None:
    (run,) = world.get("/trajectories", limit=1)["items"]

    async def body(c: httpx.AsyncClient) -> list[Any]:
        async with c.stream("GET", f"/api/trajectories/{run['trajectory_id']}/stream?after_seq=2") as r:
            assert r.headers["content-type"].startswith("text/event-stream")
            return [m async for m in _messages(r)]

    messages = world.call(body)
    assert [m["seq"] for kind, m in messages if kind == "trajectory_event"] == list(range(3, run["events"]))
    assert messages[-1] == ("end", {})


def test_a_running_trajectory_is_followed_live(pg_db: DbSettings, tmp_path: Path) -> None:
    """Over a real socket: the state stream shows the run while it runs, its own stream delivers new events."""

    async def main() -> None:
        owner = make_engine(pg_db)
        await register_basics(owner)
        artifacts = tracking_store()
        run = sample_trajectory(artifacts, purpose=RunPurpose.SELECTION_EVAL)
        store = TrajectoryStore(owner, sealed_trajectories)
        from evoloop.trajectory.store import _header_of

        sink = store.sink(_header_of(run), artifacts)
        app = make_app(pg_db, tmp_path)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
        serving = asyncio.create_task(server.serve())
        try:
            async with asyncio.timeout(60):
                while not server.started:
                    await asyncio.sleep(0.02)
                port = server.servers[0].sockets[0].getsockname()[1]
                async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", headers=AUTH, timeout=30) as c:
                    async with c.stream("GET", "/api/live") as r:
                        states = _messages(r)
                        assert (await anext(states))[1]["running"] == []
                        await sink.emit(run.events[0])
                        (live,) = (await anext(states))[1]["running"]
                        assert (live["trajectory_id"], live["events"]) == (run.trajectory_id, 1)
                    async with c.stream("GET", f"/api/trajectories/{run.trajectory_id}/stream") as r:
                        follow = _messages(r)
                        assert (await anext(follow))[1]["seq"] == 0
                        for event in run.events[1:]:
                            await sink.emit(event)
                            assert (await anext(follow))[1]["seq"] == event.seq
                        await store.finalize(run, artifacts.records.values())
                        assert await anext(follow) == ("end", {})
        finally:
            server.should_exit = True
            await serving
            await owner.dispose()

    asyncio.run(main())
