"""Helpers for tests that need Postgres. Such tests are marked ``postgres`` and skip cleanly when no server is
reachable (``docker compose up -d postgres`` starts one).

Credentials: ``EVOLOOP_PG_*`` from the process environment, else those keys only from the repo's ``.env`` (no other
value from it, so API keys never reach tests). Every test gets its own database cloned from a migrated template and
dropped afterwards, so tests never touch the development database.

Roles are cluster-wide, so tests never set role passwords: they connect as the owner and assume the restricted role
through the ``role`` startup parameter (``make_engine(assume_role=...)``), which is subject to exactly the same
privilege checks.
"""

from __future__ import annotations

import asyncio
import functools
import os
import secrets
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import text

from evoloop.db import migrate
from evoloop.db.engine import make_engine
from evoloop.db.settings import DbConfigError, DbSettings

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "evoloop_test_"


def _env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k.startswith("EVOLOOP_PG_")}
    if "EVOLOOP_PG_PASSWORD" in env:
        return env
    dotenv = ROOT / ".env"
    if dotenv.is_file():
        for raw in dotenv.read_text(encoding="utf-8").splitlines():
            key, sep, value = raw.strip().partition("=")
            if sep and key.startswith("EVOLOOP_PG_") and value.strip():
                env.setdefault(key, value.strip().strip("'\""))
    return env


@functools.cache
def owner_settings() -> DbSettings | None:
    try:
        return DbSettings.from_env("owner", _env())
    except DbConfigError:
        return None


async def _admin(sql: str) -> None:
    settings = owner_settings()
    assert settings is not None
    engine = make_engine(settings, database="postgres", connect_timeout_s=5)
    try:
        async with engine.connect() as conn:
            conn = await conn.execution_options(isolation_level="AUTOCOMMIT")
            await conn.execute(text(sql))
    finally:
        await engine.dispose()


@functools.cache
def postgres_unavailable_reason() -> str | None:
    if owner_settings() is None:
        return "EVOLOOP_PG_PASSWORD not set (environment or .env)"
    try:
        asyncio.run(_admin("SELECT 1"))
    except Exception as exc:
        return f"postgres not reachable: {type(exc).__name__}"
    return None


requires_postgres = [
    pytest.mark.postgres,
    pytest.mark.skipif(postgres_unavailable_reason() is not None, reason=postgres_unavailable_reason() or ""),
]


@pytest.fixture(scope="session")
def pg_template() -> Iterator[str]:
    """A database migrated to head, used as the template for each test database."""
    name = f"{PREFIX}tpl_{secrets.token_hex(4)}"
    asyncio.run(_admin(f"CREATE DATABASE {name}"))

    async def _migrate() -> None:
        settings = owner_settings()
        assert settings is not None
        engine = make_engine(settings, database=name)
        try:
            await migrate.upgrade(engine)
        finally:
            await engine.dispose()

    try:
        asyncio.run(_migrate())
        yield name
    finally:
        asyncio.run(_admin(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)"))


@pytest.fixture
def pg_db(pg_template: str) -> Iterator[DbSettings]:
    """Owner settings for a fresh database at the migration head."""
    settings = owner_settings()
    assert settings is not None
    name = f"{PREFIX}{secrets.token_hex(6)}"
    asyncio.run(_admin(f"CREATE DATABASE {name} TEMPLATE {pg_template}"))
    try:
        yield settings.with_database(name)
    finally:
        asyncio.run(_admin(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)"))


@pytest.fixture
def pg_empty() -> Iterator[DbSettings]:
    """Owner settings for a fresh, empty (unmigrated) database."""
    settings = owner_settings()
    assert settings is not None
    name = f"{PREFIX}{secrets.token_hex(6)}"
    asyncio.run(_admin(f"CREATE DATABASE {name}"))
    try:
        yield settings.with_database(name)
    finally:
        asyncio.run(_admin(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)"))
