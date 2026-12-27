"""M5 through the CLI: propose candidates from recorded experiences (fake improver), list and show them, approve a
high-risk one as the operator, and query lineage."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from evoloop.analysis.analyzer import Analyzer
from evoloop.analysis.store import ExperienceStore
from evoloop.cli import main
from evoloop.db.engine import make_engine
from evoloop.db.settings import DbSettings
from evoloop.memory.embedding import HashingEmbedder
from tests import factories
from tests.db_samples import register_basics
from tests.integration.test_db_cli import use_db
from tests.integration.test_memory_store import stored
from tests.pg_support import requires_postgres

pytestmark = requires_postgres


def cli(capsys: pytest.CaptureFixture[str], *argv: str) -> Any:
    code = main([*argv, "--db-role", "owner"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    return json.loads(captured.out)


def script(path: Path, *ops: list[dict[str, Any]]) -> str:
    rules = [
        {
            "finish_reason": "tool_calls",
            "tool_calls": [
                {
                    "call_id": f"p{i}",
                    "name": "propose_patch",
                    "arguments": {"ops": o, "description": f"Change {i}.", "expected_benefit": "Better runs."},
                }
            ],
        }
        for i, o in enumerate(ops)
    ]
    path.write_text(yaml.safe_dump({"rules": rules}), encoding="utf-8")
    return str(path)


def test_propose_list_approve_and_lineage(
    pg_db: DbSettings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_db(monkeypatch, pg_db, tmp_path)
    monkeypatch.setenv("EVOLOOP_ENV_FILE", str(tmp_path / "no.env"))
    monkeypatch.setenv("EVOLOOP_HARNESS_STORE", str(tmp_path / "store"))

    async def seed() -> None:
        engine = make_engine(pg_db)
        try:
            await register_basics(engine)
            experiences = ExperienceStore(engine)
            for t in await stored(engine, ["repo00-t00", "repo00-t01", "repo01-t00"]):
                await experiences.record(await Analyzer().report(t, False))
            await experiences.cluster(HashingEmbedder(), 0.8)
        finally:
            await engine.dispose()

    asyncio.run(seed())
    model = str(factories.CONFIGS / "models" / "fake-improver.yaml")
    low = script(
        tmp_path / "low.yaml",
        [{"op": "replace", "path": "/planning/max_plan_steps", "value": 5}],
        [{"op": "replace", "path": "/tools/permissions/allowed_executables", "value": ["python"]}],
    )
    proposed = cli(
        capsys,
        "candidates",
        "propose",
        "--strategy",
        "planning_policy",
        "--model",
        model,
        "--fake-script",
        low,
        "--n",
        "2",
    )
    first, forbidden = proposed["candidates"]
    assert first["status"] == "proposed" and first["git_commit"]
    assert forbidden["status"] == "invalid" and "not allowed for strategy" in forbidden["invalid_reason"]

    high = script(
        tmp_path / "high.yaml", [{"op": "add", "path": "/tools/permissions/allowed_executables/-", "value": "make"}]
    )
    (waiting,) = cli(
        capsys, "candidates", "propose", "--strategy", "tool_policy", "--model", model, "--fake-script", high
    )["candidates"]
    assert waiting["status"] == "awaiting_approval" and waiting["risk_level"] == "high"

    listed = cli(capsys, "candidates", "list")["candidates"]
    assert sorted(c["status"] for c in listed) == ["awaiting_approval", "invalid", "proposed"]
    shown = cli(capsys, "candidates", "show", first["candidate_id"])
    assert shown["patch"]["ops"][0]["path"] == "/planning/max_plan_steps"

    approved = cli(capsys, "candidates", "approve", waiting["candidate_id"], "--note", "make is safe here")
    assert approved["status"] == "proposed" and approved["approval_state"] == "approved"

    lineage = cli(capsys, "lineage", first["child"])
    assert [(e["parent_hash"], e["candidate_id"]) for e in lineage["edges"]] == [
        (factories.v0_bundle().content_hash(), first["candidate_id"])
    ]
    below = cli(capsys, "lineage", factories.v0_bundle().content_hash(), "--descendants")
    assert {e["candidate_id"] for e in below["edges"]} == {first["candidate_id"], waiting["candidate_id"]}
