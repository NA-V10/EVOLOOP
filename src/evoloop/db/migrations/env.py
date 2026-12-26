"""Alembic environment. Migrations run only through :mod:`evoloop.db.migrate`, which passes an open connection."""

from __future__ import annotations

from alembic import context
from sqlalchemy.engine import Connection

connection = context.config.attributes.get("connection")
if not isinstance(connection, Connection):
    raise RuntimeError("run migrations with `evoloop db upgrade` (evoloop.db.migrate), not the alembic CLI")

context.configure(connection=connection, target_metadata=None, transaction_per_migration=True)
with context.begin_transaction():
    context.run_migrations()
