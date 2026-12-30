"""API settings. Secrets come only from the environment (the CLI fills it from the gitignored ``.env``)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from pydantic import SecretStr

TOKEN_ENV = "EVOLOOP_API_TOKEN"  # noqa: S105 - the variable's name, not a secret
MIN_TOKEN = 32
LOOPBACK = ("127.0.0.1", "localhost", "::1")


class ApiConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class ApiSettings:
    token: SecretStr
    artifacts: Path = Path("var/artifacts")
    reports: Path = Path("var/reports")
    """Where ``evoloop experiment report --out var/reports/<name>`` puts study reports."""
    benchmarks: Path = Path("benchmarks")
    allowed_hosts: tuple[str, ...] = ("127.0.0.1", "localhost")
    poll_seconds: float = 1.0
    """How often a live stream looks for new rows."""

    @classmethod
    def from_env(cls, artifacts: Path, env: Mapping[str, str] | None = None) -> ApiSettings:
        token = (os.environ if env is None else env).get(TOKEN_ENV, "")
        if len(token) < MIN_TOKEN:
            raise ApiConfigError(
                f"{TOKEN_ENV} must be set to a random value of at least {MIN_TOKEN} characters (put it in .env)"
            )
        return cls(token=SecretStr(token), artifacts=artifacts)
