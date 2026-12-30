"""Two real API servers on throwaway databases, for the dashboard's browser tests: ``python -m tests.dashboard_demo``.

* port 58101: a finished scripted study of B0 to B4 with its report, and two experiments that stopped because a
  high-risk change needs a decision. Once someone decides, the experiment is run again, as an operator would do.
* port 58102: an empty database.

The numbers come from scripted agents on fake sandboxes. They show that the dashboard works and are no research result.
The development database is never touched. The databases are dropped at the next start.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import uvicorn

from evoloop.db import migrate
from evoloop.db.engine import make_engine
from evoloop.db.settings import DbSettings
from evoloop.experiments.manager import ApprovalRequiredError
from tests.api_support import make_app
from tests.pg_support import PREFIX, _admin, owner_settings
from tests.study_support import ScriptedImprover, Study, run_fixed_arm, study_config, with_study, write_report

STUDY_PORT, EMPTY_PORT = 58101, 58102
ARMS = ("B0", "B1", "B2", "B3", "B4")
WAITING = ("approval-one", "approval-two")


async def fresh(name: str) -> DbSettings:
    settings = owner_settings()
    if settings is None:
        raise SystemExit("EVOLOOP_PG_PASSWORD is not set (environment or .env)")
    await asyncio.to_thread(lambda: asyncio.run(_recreate(PREFIX + name)))
    db = settings.with_database(PREFIX + name)
    engine = make_engine(db)
    try:
        await migrate.upgrade(engine)
    finally:
        await engine.dispose()
    return db


async def _recreate(name: str) -> None:
    await _admin(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
    await _admin(f"CREATE DATABASE {name}")


def server(db: DbSettings, tmp: Path, port: int) -> uvicorn.Server:
    app = make_app(db, tmp, poll_seconds=0.5)
    return uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))


async def ask(s: Study, name: str) -> bool:
    """Runs the experiment until it ends (True) or stops for a decision (False)."""
    try:
        await run_fixed_arm(s, "tool_policy", name=name)
    except ApprovalRequiredError:
        return False
    return True


async def main(root: Path) -> None:
    study_dir, empty_dir = root / "study", root / "empty"
    study_dir.mkdir()
    empty_dir.mkdir()
    db, empty = await fresh("demo_study"), await fresh("demo_empty")

    async def body(s: Study) -> None:
        await s.run(*(study_config(a) for a in ARMS))
        await write_report(db, study_dir, [f"scripted.{a.lower()}-s3" for a in ARMS])
        s.improver = ScriptedImprover(ask=True)
        waiting = [name for name in WAITING if not await ask(s, name)]
        serving = [
            asyncio.create_task(server(db, study_dir, STUDY_PORT).serve()),
            asyncio.create_task(server(empty, empty_dir, EMPTY_PORT).serve()),
        ]
        print("ready", flush=True)
        while not any(t.done() for t in serving):
            await asyncio.sleep(1)
            waiting = [name for name in waiting if not await ask(s, name)]

    await with_study(db, study_dir, body)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="evoloop-dashboard-demo-", ignore_cleanup_errors=True) as folder:
        asyncio.run(main(Path(folder)))
