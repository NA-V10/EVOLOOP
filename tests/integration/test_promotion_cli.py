"""M6 through the CLI: after a scripted candidate is promoted, read the pointer and the promotion records, and roll
back as the operator. A rollback cannot even be asked for with the learner login."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from evoloop.cli import main
from evoloop.db.engine import make_engine
from evoloop.db.settings import EVAL_ROLE, DbSettings
from evoloop.registry.store import PostgresRegistry
from tests.db_samples import register_basics
from tests.evaluation_support import GOOD, V0, archive_candidate, evaluator
from tests.integration.test_db_cli import use_db
from tests.pg_support import requires_postgres

pytestmark = requires_postgres


def cli(capsys: pytest.CaptureFixture[str], *argv: str) -> Any:
    code = main(list(argv))
    captured = capsys.readouterr()
    assert code == 0, captured.err
    return json.loads(captured.out)


def test_pointer_promotions_and_rollback(
    pg_db: DbSettings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def promote() -> str:
        owner, ev = make_engine(pg_db), make_engine(pg_db, assume_role=EVAL_ROLE)
        try:
            await register_basics(owner)
            agent = await PostgresRegistry(owner).ensure_agent("cli-agent")
            await PostgresRegistry(ev).initialize("exp-cli", agent, V0.content_hash(), "start")
            c = await archive_candidate(owner, GOOD, store=tmp_path / "store")
            await evaluator(ev, agent, experiment_id="exp-cli").evaluate(c.candidate_id)
            return c.child_version_hash or ""
        finally:
            await owner.dispose()
            await ev.dispose()

    child = asyncio.run(promote())
    use_db(monkeypatch, pg_db, tmp_path)
    where = ("--experiment", "exp-cli", "--agent", "cli-agent")
    assert cli(capsys, "pointer", *where, "--db-role", "owner")["active"] == child
    kinds = [
        p["kind"] for p in cli(capsys, "promotions", "--experiment", "exp-cli", "--db-role", "owner")["promotions"]
    ]
    assert kinds == ["initialize", "promote"]

    with pytest.raises(SystemExit):  # argparse: the operator login only
        main(["rollback", *where, "--reason", "x", "--db-role", "learner"])
    capsys.readouterr()
    back = cli(capsys, "rollback", *where, "--reason", "manual review found a problem")
    assert (back["kind"], back["from_version_hash"], back["to_version_hash"]) == ("rollback", child, V0.content_hash())
    assert cli(capsys, "pointer", *where, "--db-role", "owner")["active"] == V0.content_hash()
    assert main(["rollback", *where, "--reason", "again"]) == 2  # a refused command: v0 has no parent
    assert "no parent" in capsys.readouterr().err
    assert main(["pointer", "--experiment", "exp-cli", "--agent", "nobody", "--db-role", "owner"]) == 2
