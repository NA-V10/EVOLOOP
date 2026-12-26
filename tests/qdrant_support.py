"""Helpers for tests that need the Qdrant server. Such tests are marked ``qdrant`` and skip cleanly when none is
reachable (``docker compose up -d qdrant`` starts one).

Settings: ``EVOLOOP_QDRANT_*`` from the process environment, else those keys only from the repo's ``.env`` (no other
value from it). Each test uses its own collection prefix and drops its collections afterwards, so tests never touch
the development collections.
"""

from __future__ import annotations

import asyncio
import functools
import os
import secrets

import pytest

from evoloop.memory.vector import QdrantSettings, VectorConfigError
from tests.pg_support import ROOT


def _env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k.startswith("EVOLOOP_QDRANT_")}
    if "EVOLOOP_QDRANT_API_KEY" in env:
        return env
    dotenv = ROOT / ".env"
    if dotenv.is_file():
        for raw in dotenv.read_text(encoding="utf-8").splitlines():
            key, sep, value = raw.strip().partition("=")
            if sep and key.startswith("EVOLOOP_QDRANT_") and value.strip():
                env.setdefault(key, value.strip().strip("'\""))
    return env


@functools.cache
def qdrant_settings() -> QdrantSettings | None:
    try:
        settings = QdrantSettings.from_env(_env())
    except VectorConfigError:
        return None
    return settings if settings.api_key is not None else None


async def _ping(settings: QdrantSettings) -> None:
    client = settings.client()
    try:
        await client.get_collections()
    finally:
        await client.close()


@functools.cache
def qdrant_unavailable_reason() -> str | None:
    settings = qdrant_settings()
    if settings is None:
        return "EVOLOOP_QDRANT_API_KEY not set (environment or .env)"
    try:
        asyncio.run(_ping(settings))
    except Exception as exc:
        return f"qdrant not reachable: {type(exc).__name__}"
    return None


def collection_prefix() -> str:
    return f"evoloop-test-{secrets.token_hex(4)}"


requires_qdrant = [
    pytest.mark.qdrant,
    pytest.mark.skipif(qdrant_unavailable_reason() is not None, reason=qdrant_unavailable_reason() or ""),
]
