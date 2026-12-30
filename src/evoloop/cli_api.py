"""``evoloop api serve`` runs the REST API for the dashboard; ``evoloop api schema`` writes its OpenAPI document.

The server listens on the loopback interface only and needs ``EVOLOOP_API_TOKEN`` (at least 32 random characters) in the
environment or ``.env``. It reads with the evaluation login; approval decisions use the owner login, if its password is
set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import uvicorn
from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.api.app import create_app
from evoloop.api.settings import LOOPBACK, ApiConfigError, ApiSettings
from evoloop.cli_db import DbCliError, artifact_root, engine_for
from evoloop.db import migrate
from evoloop.db.engine import make_engine
from evoloop.db.settings import DbConfigError, DbSettings

SCHEMA_PATH = Path("dashboard/openapi.json")


def openapi_text() -> str:
    """The API's OpenAPI document. Nothing is connected: the settings are placeholders."""
    engine = make_engine(DbSettings.from_env("eval", {"EVOLOOP_DB_EVAL_PASSWORD": "unused"}))
    settings = ApiSettings.from_env(Path("unused"), {"EVOLOOP_API_TOKEN": "unused" * 8})
    return json.dumps(create_app(settings, engine).openapi(), indent=2, sort_keys=True) + "\n"


async def check_revision(engine: AsyncEngine) -> None:
    current, head = await migrate.current(engine), migrate.head_revision()
    if current != head:
        raise DbCliError(f"the database is at migration {current}, this version needs {head}: run evoloop db upgrade")


async def api_command(args: argparse.Namespace) -> dict[str, object]:
    if args.api_command == "schema":
        path = Path(args.out)
        path.write_text(openapi_text(), encoding="utf-8", newline="\n")
        return {"schema": str(path)}
    if args.host not in LOOPBACK:
        raise DbCliError(f"the API only listens on the loopback interface ({', '.join(LOOPBACK)}), not {args.host}")
    try:
        settings = ApiSettings.from_env(artifact_root())
        reader = make_engine(DbSettings.from_env("eval"), read_only=True)
    except (ApiConfigError, DbConfigError) as exc:
        raise DbCliError(str(exc)) from exc
    try:
        DbSettings.from_env("owner")
        can_decide = True
    except DbConfigError:
        can_decide = False
    owner = engine_for("owner") if can_decide else None
    try:
        # the evaluation role cannot read the migration table
        if owner is not None:
            await check_revision(owner)
    finally:
        if owner is not None:
            await owner.dispose()
    app = create_app(settings, reader, (lambda: engine_for("owner")) if can_decide else None)
    server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, log_level="info", server_header=False))
    await server.serve()
    return {"stopped": True}


def add_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    api = sub.add_parser("api", help="REST API for the dashboard (M9)")
    apis = api.add_subparsers(dest="api_command", required=True)
    serve = apis.add_parser("serve", help="serve the API on the loopback interface")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=58000)
    schema = apis.add_parser("schema", help="write the OpenAPI document the dashboard's types are generated from")
    schema.add_argument("--out", default=str(SCHEMA_PATH))
