"""M2 exit criterion: migrations go up and down cleanly, and the migrated schema matches ``evoloop.db.tables``."""

from __future__ import annotations

import asyncio
from typing import Any

from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

import evoloop.db.sealed_tables  # noqa: F401 - registers the sealed tables on the shared metadata
from evoloop.db import migrate
from evoloop.db.engine import make_engine
from evoloop.db.settings import DbSettings
from evoloop.db.tables import IMMUTABLE_TABLES, metadata
from tests.pg_support import requires_postgres

pytestmark = requires_postgres
SCHEMAS = ("core", "sealed", "audit")


async def _snapshot(engine: AsyncEngine) -> dict[str, list[Any]]:
    """Everything a migration creates, in a comparable form."""
    queries = {
        "schemas": "SELECT nspname FROM pg_namespace WHERE nspname IN ('core','sealed','audit') ORDER BY 1",
        "columns": (
            "SELECT table_schema, table_name, column_name, data_type, is_nullable, column_default"
            " FROM information_schema.columns WHERE table_schema IN ('core','sealed','audit') ORDER BY 1, 2, 3"
        ),
        "constraints": (
            "SELECT n.nspname, conrelid::regclass::text, conname, pg_get_constraintdef(c.oid)"
            " FROM pg_constraint c JOIN pg_namespace n ON n.oid = c.connamespace"
            " WHERE n.nspname IN ('core','sealed','audit') ORDER BY 1, 2, 3"
        ),
        "triggers": (
            "SELECT tgrelid::regclass::text, tgname, pg_get_triggerdef(t.oid) FROM pg_trigger t"
            " WHERE NOT tgisinternal ORDER BY 1, 2"
        ),
        "functions": (
            "SELECT p.proname, md5(p.prosrc) FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace"
            " WHERE n.nspname = 'core' ORDER BY 1"
        ),
        "grants": (
            "SELECT grantee, table_schema, table_name, privilege_type FROM information_schema.role_table_grants"
            " WHERE table_schema IN ('core','sealed','audit') AND grantee LIKE 'evoloop\\_%' ORDER BY 1, 2, 3, 4"
        ),
    }
    async with engine.connect() as conn:
        return {k: [tuple(r) for r in (await conn.execute(text(q))).all()] for k, q in queries.items()}


def test_migrations_up_down_up(pg_empty: DbSettings) -> None:
    async def main() -> None:
        engine = make_engine(pg_empty)
        try:
            assert await migrate.current(engine) is None
            await migrate.upgrade(engine)
            assert await migrate.current(engine) == migrate.head_revision()
            first = await _snapshot(engine)
            assert [s for (s,) in first["schemas"]] == sorted(SCHEMAS)
            assert first["triggers"] and first["grants"]

            await migrate.downgrade(engine)
            assert await migrate.current(engine) is None
            gone = await _snapshot(engine)
            assert not any(gone[k] for k in ("schemas", "columns", "constraints", "triggers", "functions", "grants"))

            await migrate.upgrade(engine)
            assert await _snapshot(engine) == first, "a second upgrade must recreate exactly the same schema"
        finally:
            await engine.dispose()

    asyncio.run(main())


def test_migrated_schema_matches_table_definitions(pg_db: DbSettings) -> None:
    async def main() -> list[Any]:
        engine = make_engine(pg_db)
        try:
            async with engine.connect() as conn:

                def diff(sync_conn: Any) -> list[Any]:
                    ctx = MigrationContext.configure(
                        sync_conn,
                        opts={
                            "include_schemas": True,
                            "include_name": lambda name, kind, _parent: kind != "schema" or name in SCHEMAS,
                            "compare_type": True,
                            "compare_server_default": True,
                        },
                    )
                    return list(compare_metadata(ctx, metadata))

                return await conn.run_sync(diff)
        finally:
            await engine.dispose()

    assert asyncio.run(main()) == []


def test_every_immutable_table_has_its_triggers(pg_db: DbSettings) -> None:
    async def main() -> set[tuple[str, str]]:
        engine = make_engine(pg_db)
        try:
            async with engine.connect() as conn:
                rows = await conn.execute(
                    text(
                        "SELECT tgrelid::regclass::text, p.proname FROM pg_trigger t"
                        " JOIN pg_proc p ON p.oid = t.tgfoid WHERE NOT tgisinternal"
                    )
                )
                return {(str(a), str(b)) for a, b in rows.all()}
        finally:
            await engine.dispose()

    triggers = asyncio.run(main())
    for table in IMMUTABLE_TABLES:
        assert (table, "reject_mutation") in triggers, table
    for schema in ("core", "sealed"):
        assert (f"{schema}.trajectories", "guard_trajectory") in triggers
        assert (f"{schema}.trajectory_events", "guard_event") in triggers
