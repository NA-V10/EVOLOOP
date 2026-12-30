"""Helpers for the API tests: the application on a test database, called in process."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI

from evoloop.api.app import create_app
from evoloop.api.settings import ApiSettings
from evoloop.db.engine import make_engine
from evoloop.db.settings import EVAL_ROLE, DbSettings
from tests.factories import ROOT

TOKEN = "test-token-" + "x" * 32
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def make_app(db: DbSettings, tmp: Path, *, operator: bool = True, poll_seconds: float = 0.05) -> FastAPI:
    env = {"EVOLOOP_API_TOKEN": TOKEN}
    base = ApiSettings.from_env(tmp / "artifacts", env)
    settings = ApiSettings(base.token, base.artifacts, tmp / "reports", ROOT / "benchmarks", poll_seconds=poll_seconds)
    reader = make_engine(db, assume_role=EVAL_ROLE, read_only=True)
    return create_app(settings, reader, (lambda: make_engine(db)) if operator else None)


@asynccontextmanager
async def client(app: FastAPI, headers: dict[str, str] | None = None) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app, raise_app_exceptions=False)
    try:
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1", headers=AUTH if headers is None else headers
        ) as c:
            yield c
    finally:
        await app.state.reader.dispose()


async def ok(c: httpx.AsyncClient, path: str, **params: Any) -> Any:
    response = await c.get(f"/api{path}", params=params)
    assert response.status_code == 200, f"{path}: {response.status_code} {response.text}"
    return response.json()


async def crawl(c: httpx.AsyncClient) -> dict[str, str]:
    """The body of every GET route that answers with records, following every id the lists give."""
    seen: dict[str, str] = {}

    async def get(path: str) -> Any:
        response = await c.get(f"/api{path}")
        seen[path] = response.text
        assert response.status_code < 500, f"{path}: {response.text}"
        return response.json() if response.status_code == 200 else None

    async def pages(path: str) -> list[Any]:
        items: list[Any] = []
        cursor = ""
        while True:
            page = await get(f"{path}?limit=40{cursor}")
            items += page["items"]
            if page["next_cursor"] is None:
                return items
            cursor = f"&after={page['next_cursor']}"

    for path in (
        "/benchmarks",
        "/experiences/clusters",
        "/memory/summary",
        "/memory/graph",
        "/metrics",
        "/evolution/lineage",
    ):
        await get(path)
    for path in ("/tasks", "/experiences", "/memory", "/skills"):
        await pages(path)
    for t in await pages("/trajectories"):
        tid = t["trajectory_id"]
        detail = await get(f"/trajectories/{tid}")
        events = (await get(f"/trajectories/{tid}/events?limit=500"))["items"]
        refs = {v for e in events for k, v in e.items() if k.endswith("_ref") and v}
        for ref in refs | ({detail["final_patch_ref"]} - {None}):
            await get(f"/trajectories/{tid}/artifacts/{ref}")
    for a in await pages("/agents"):
        await get(f"/agents/{a['agent_id']}/versions")
    for x in await pages("/evolution/candidates"):
        await get(f"/evolution/candidates/{x['candidate']['candidate_id']}")
    for n in (await get("/evolution/lineage"))["nodes"]:
        await get(f"/versions/{n['version_hash']}")
    for f in await get("/learning-policies"):
        await get(f"/learning-policies/{f['family']}")
    for e in await get("/experiments"):
        for path in (
            f"/experiments/{e['experiment_id']}",
            f"/experiments/{e['experiment_id']}/results",
            f"/evolution/lineage?experiment_id={e['experiment_id']}",
            f"/metrics?experiment_id={e['experiment_id']}",
        ):
            await get(path)
    for s in await get("/studies"):
        await get(f"/studies/{s['plan_hash']}/report")
    return seen
