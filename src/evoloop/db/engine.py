"""Async engine construction."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine

from evoloop.db.settings import EVAL_ROLE, LEARNER_ROLE, DbSettings


def make_engine(
    settings: DbSettings,
    *,
    assume_role: str | None = None,
    database: str | None = None,
    connect_timeout_s: float = 10.0,
    read_only: bool = False,
) -> AsyncEngine:
    """Engine for ``settings``. ``read_only`` makes every transaction refuse writes (the API's read side).

    ``assume_role`` makes every connection act as that role (privilege tests only). Tests use it so they can check
    what each restricted role may do without setting cluster-wide role passwords; production connects with each role's
    own login.
    """
    server: dict[str, str] = {"default_transaction_read_only": "on"} if read_only else {}
    if assume_role is not None:
        if assume_role not in (LEARNER_ROLE, EVAL_ROLE):
            raise ValueError(f"unknown role {assume_role!r}")
        # A startup parameter, not a SET ROLE statement: a SET ROLE inside a transaction is undone by the next
        # rollback, which would silently turn the connection back into the owner.
        server["role"] = assume_role
    connect_args: dict[str, Any] = {"timeout": connect_timeout_s}
    if server:
        connect_args["server_settings"] = server
    engine = create_async_engine(settings.url(database), pool_pre_ping=True, connect_args=connect_args)
    return engine


@asynccontextmanager
async def transaction(engine: AsyncEngine, conn: AsyncConnection | None = None) -> AsyncIterator[AsyncConnection]:
    """Join the caller's transaction when ``conn`` is given, otherwise run in a fresh one."""
    if conn is not None:
        yield conn
        return
    async with engine.begin() as fresh:
        yield fresh
