"""M3 end to end through the CLI (Postgres + the Qdrant server): analyze -> consolidate -> search -> trace.

Pilot trajectories are refused; every retrieval is logged; consolidated knowledge traces back to trajectories.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from sqlalchemy import text

from evoloop.cli import main
from evoloop.contracts.enums import MemoryType, RunPurpose
from evoloop.db.engine import make_engine
from evoloop.db.settings import DbSettings
from evoloop.memory.vector import QdrantIndex
from tests.db_samples import register_basics
from tests.integration.test_db_cli import use_db
from tests.integration.test_memory_store import stored
from tests.pg_support import requires_postgres
from tests.qdrant_support import collection_prefix, qdrant_settings, requires_qdrant

pytestmark = [*requires_qdrant, *requires_postgres]


def cli(capsys: pytest.CaptureFixture[str], *argv: str) -> dict[str, object]:
    code = main([*argv, "--db-role", "owner"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    result: dict[str, object] = json.loads(captured.out)
    return result


def test_analyze_consolidate_search_trace(
    pg_db: DbSettings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = qdrant_settings()
    assert settings is not None and settings.api_key is not None
    prefix = collection_prefix()
    use_db(monkeypatch, pg_db, tmp_path)
    monkeypatch.setenv("EVOLOOP_ENV_FILE", str(tmp_path / "no.env"))
    monkeypatch.setenv("EVOLOOP_QDRANT_URL", settings.url)
    monkeypatch.setenv("EVOLOOP_QDRANT_API_KEY", settings.api_key.get_secret_value())
    monkeypatch.setenv("EVOLOOP_QDRANT_PREFIX", prefix)

    async def seed() -> tuple[list[str], str]:
        engine = make_engine(pg_db)
        try:
            await register_basics(engine)
            train = await stored(engine, ["repo00-t00", "repo00-t01", "repo01-t00"])
            (pilot,) = await stored(engine, ["repo00-t00"], RunPurpose.PILOT)
            return [t.trajectory_id for t in train], pilot.trajectory_id
        finally:
            await engine.dispose()

    train_ids, pilot_id = asyncio.run(seed())
    try:
        analyzed = cli(capsys, "analyze")
        assert analyzed["analyzed"] == 3  # the pilot run is never picked up
        assert {r["trajectory_id"] for r in analyzed["results"]} == set(train_ids)  # type: ignore[union-attr,index]
        refused = cli(capsys, "analyze", pilot_id)
        assert "refused" in refused["results"][0]  # type: ignore[index]
        assert cli(capsys, "analyze")["analyzed"] == 0  # idempotent

        stats = cli(capsys, "experiences", "stats")["stats"]
        assert {(s["category"], s["attribution"], s["count"]) for s in stats} == {  # type: ignore[union-attr,index]
            ("test_interpretation", "model", 3),
            ("tool_selection", "model", 3),
        }

        consolidated = cli(capsys, "memory", "consolidate")
        assert consolidated["patterns"] == 2 and len(consolidated["created"]) == 2  # type: ignore[arg-type]
        knowledge = consolidated["created"][0]  # type: ignore[index]
        trace = cli(capsys, "memory", "trace", knowledge)
        assert set(trace["trajectories"]) == set(train_ids)  # type: ignore[arg-type]

        snap = cli(capsys, "memory", "snapshot")
        assert snap["item_count"] == 5  # 3 episodes + 2 knowledge items
        found = cli(capsys, "memory", "search", "finish while visible tests fail", "--type", "semantic", "--k", "1")
        assert len(found["items"]) == 1  # type: ignore[arg-type]
        pinned = cli(capsys, "memory", "search", "tests", "--snapshot", str(snap["snapshot_id"]))
        assert cli(capsys, "memory", "reindex")["reindexed"] == {"episodic": 3, "semantic": 2, "procedural": 0,
                                                                 "improvement": 0}  # fmt: skip

        async def logged() -> list[str]:
            engine = make_engine(pg_db)
            try:
                async with engine.connect() as conn:
                    rows = await conn.execute(text("SELECT id::text FROM core.retrieval_logs ORDER BY created_at"))
                    return [r for (r,) in rows]
            finally:
                await engine.dispose()

        assert asyncio.run(logged()) == [found["retrieval_id"], pinned["retrieval_id"]]
    finally:

        async def cleanup() -> None:
            client = settings.client()
            try:
                index = QdrantIndex(client, "hashing-v1-384", 384, prefix=prefix)
                for memory_type in MemoryType:
                    await index.drop(memory_type)
            finally:
                await client.close()

        asyncio.run(cleanup())
