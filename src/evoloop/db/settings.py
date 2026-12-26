"""Database connection settings, read from the environment only (the CLI fills it from a gitignored ``.env``).

Three roles connect (data-model.md section 1):

* ``owner``: the account that owns the schemas and runs migrations (``EVOLOOP_PG_USER`` / ``EVOLOOP_PG_PASSWORD``).
* ``learner``: login role ``evoloop_learner``; read/write ``core``, insert-only ``audit``, **no** access to ``sealed``.
* ``eval``: login role ``evoloop_eval``; read ``core``, read/write ``sealed``, insert-only ``audit``.

Passwords are held as :class:`pydantic.SecretStr` and never appear in ``repr``, logs or error messages; the
SQLAlchemy URL built here masks them too.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from pydantic import SecretStr
from sqlalchemy.engine import URL

DbRole = Literal["owner", "learner", "eval"]

LEARNER_ROLE = "evoloop_learner"
EVAL_ROLE = "evoloop_eval"
ROLE_PASSWORD_ENV: dict[str, str] = {
    LEARNER_ROLE: "EVOLOOP_DB_LEARNER_PASSWORD",
    EVAL_ROLE: "EVOLOOP_DB_EVAL_PASSWORD",
}


class DbConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class DbSettings:
    host: str
    port: int
    database: str
    user: str
    password: SecretStr

    def __repr__(self) -> str:
        return f"DbSettings({self.user}@{self.host}:{self.port}/{self.database})"

    def url(self, database: str | None = None) -> URL:
        return URL.create(
            "postgresql+asyncpg",
            username=self.user,
            password=self.password.get_secret_value(),
            host=self.host,
            port=self.port,
            database=database or self.database,
        )

    def with_database(self, database: str) -> DbSettings:
        return DbSettings(self.host, self.port, database, self.user, self.password)

    @classmethod
    def from_env(cls, role: DbRole = "owner", env: dict[str, str] | None = None) -> DbSettings:
        e = dict(os.environ) if env is None else env
        host = e.get("EVOLOOP_PG_HOST", "127.0.0.1")
        try:
            port = int(e.get("EVOLOOP_PG_PORT", "55432"))
        except ValueError as exc:
            raise DbConfigError("EVOLOOP_PG_PORT must be an integer") from exc
        database = e.get("EVOLOOP_PG_DB", "evoloop")
        if role == "owner":
            user, var = e.get("EVOLOOP_PG_USER", "evoloop"), "EVOLOOP_PG_PASSWORD"
        else:
            user = LEARNER_ROLE if role == "learner" else EVAL_ROLE
            var = ROLE_PASSWORD_ENV[user]
        password = e.get(var)
        if not password:
            raise DbConfigError(f"{var} is not set (put it in .env)")
        return cls(host, port, database, user, SecretStr(password))
