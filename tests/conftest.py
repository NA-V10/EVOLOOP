"""Test-wide fixtures."""

from __future__ import annotations

import pytest

from tests.pg_support import pg_db, pg_empty, pg_template

__all__ = ["pg_db", "pg_empty", "pg_template"]


@pytest.fixture(autouse=True)
def _no_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Keep the developer's real .env (API keys, budget) out of tests that call the CLI."""
    monkeypatch.setenv("EVOLOOP_ENV_FILE", str(tmp_path_factory.getbasetemp() / "no-such.env"))
