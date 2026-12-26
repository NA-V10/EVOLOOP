"""CLI commands for the database: migrations, role logins, and trajectory retrieval.

``evoloop db upgrade``        migrate to head (as the owner; creates the restricted roles without logins)
``evoloop db roles``          give ``evoloop_learner``/``evoloop_eval`` their logins, passwords from the environment
``evoloop db current``        the current migration revision
``evoloop db downgrade --yes`` drop everything (development only)
``evoloop trajectories list|show``  read stored trajectories (``--db-role``, default learner)

Passwords come only from the environment (the CLI fills it from the gitignored ``.env``) and are never printed.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.contracts.enums import RunOutcome, RunPurpose
from evoloop.db import migrate
from evoloop.db.engine import make_engine
from evoloop.db.settings import ROLE_PASSWORD_ENV, DbConfigError, DbRole, DbSettings
from evoloop.trajectory.store import TrajectoryNotFoundError, TrajectoryQuery, TrajectoryStore

ARTIFACT_ROOT_ENV = "EVOLOOP_ARTIFACT_ROOT"


class DbCliError(Exception):
    pass


def artifact_root() -> Path:
    """Where blobs of stored trajectories live; the database holds paths relative to it."""
    return Path(os.environ.get(ARTIFACT_ROOT_ENV, "var/artifacts"))


def engine_for(role: DbRole) -> AsyncEngine:
    try:
        return make_engine(DbSettings.from_env(role))
    except DbConfigError as exc:
        raise DbCliError(str(exc)) from exc


def _sql_literal(value: str) -> str:
    """A Postgres string literal (standard_conforming_strings is on by default since 9.1)."""
    return "'" + value.replace("'", "''") + "'"


async def db_command(args: argparse.Namespace) -> dict[str, object]:
    engine = engine_for("owner")
    try:
        if args.db_command == "upgrade":
            await migrate.upgrade(engine, args.revision)
        elif args.db_command == "downgrade":
            if not args.yes:
                raise DbCliError("downgrade drops every table and all stored data; pass --yes to confirm")
            await migrate.downgrade(engine, args.revision)
        elif args.db_command == "roles":
            configured = []
            async with engine.begin() as conn:
                for role, var in ROLE_PASSWORD_ENV.items():
                    password = os.environ.get(var)
                    if not password:
                        raise DbCliError(f"{var} is not set (put it in .env)")
                    await conn.exec_driver_sql(f"ALTER ROLE {role} WITH LOGIN PASSWORD {_sql_literal(password)}")
                    configured.append(role)
            return {"roles_with_login": configured, "revision": await migrate.current(engine)}
        return {"revision": await migrate.current(engine), "head": migrate.head_revision()}
    finally:
        await engine.dispose()


async def trajectories_command(args: argparse.Namespace) -> dict[str, object]:
    engine = engine_for(args.db_role)
    try:
        store = TrajectoryStore(engine)
        if args.traj_command == "show":
            try:
                return {"trajectory": (await store.get(args.trajectory_id)).model_dump(mode="json")}
            except TrajectoryNotFoundError as exc:
                raise DbCliError(f"trajectory {exc} not found") from exc
        query = TrajectoryQuery(
            purposes=frozenset(RunPurpose(p) for p in args.purpose),
            task_id=args.task,
            experiment_id=args.experiment,
            outcomes=frozenset(RunOutcome(o) for o in args.outcome) if args.outcome else None,
            finalized_only=not args.include_unfinalized,
            after=args.after,
            limit=args.limit,
        )
        page = await store.list(query)
        return {
            "trajectories": [
                {
                    "trajectory_id": r.trajectory_id,
                    "task_id": r.task_id,
                    "purpose": str(r.purpose),
                    "outcome": None if r.outcome is None else str(r.outcome),
                    "finalized": r.finalized,
                    "visible_tests_passed": None if r.visible_tests is None else r.visible_tests.all_passed,
                    "started_at": r.started_at.isoformat(),
                    "prompt_tokens": r.usage.prompt_tokens,
                    "completion_tokens": r.usage.completion_tokens,
                    "cost_usd": r.cost_usd,
                }
                for r in page.rows
            ],
            "next_cursor": page.next_cursor,
        }
    finally:
        await engine.dispose()


def add_db_role_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db-role", choices=["learner", "owner"], default="learner",
                        help="database login to use (learner: EVOLOOP_DB_LEARNER_PASSWORD)")  # fmt: skip


def add_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    db = sub.add_parser("db", help="database migrations and role logins")
    dbs = db.add_subparsers(dest="db_command", required=True)
    up = dbs.add_parser("upgrade", help="migrate to a revision (default head)")
    up.add_argument("--revision", default="head")
    down = dbs.add_parser("downgrade", help="migrate down (default base: drops everything)")
    down.add_argument("--revision", default="base")
    down.add_argument("--yes", action="store_true", help="confirm that stored data will be deleted")
    dbs.add_parser("current", help="show the current revision")
    dbs.add_parser("roles", help="enable logins for evoloop_learner/evoloop_eval (passwords from .env)")

    tr = sub.add_parser("trajectories", help="read stored trajectories")
    trs = tr.add_subparsers(dest="traj_command", required=True)
    ls = trs.add_parser("list", help="list trajectory headers")
    ls.add_argument("--purpose", action="append", required=True, choices=[str(p) for p in RunPurpose],
                    help="purpose to include (repeatable; required, so pilot runs are never implied)")  # fmt: skip
    ls.add_argument("--task")
    ls.add_argument("--experiment")
    ls.add_argument("--outcome", action="append", choices=[str(o) for o in RunOutcome])
    ls.add_argument("--include-unfinalized", action="store_true")
    ls.add_argument("--after", help="cursor from a previous page")
    ls.add_argument("--limit", type=int, default=50)
    add_db_role_arg(ls)
    show = trs.add_parser("show", help="print one trajectory with its events")
    show.add_argument("trajectory_id")
    add_db_role_arg(show)
