"""Secret redaction applied to everything leaving the runtime: events, artifacts and tool output shown to the model."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from typing import Any

from evoloop.contracts.events import TRAJECTORY_EVENT_ADAPTER, TrajectoryEvent

REDACTED = "[REDACTED]"
PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]{16,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
)
SECRET_ENV_HINTS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL")
MIN_SECRET_LEN = 8


class Redactor:
    def __init__(self, secrets: Iterable[str] = ()) -> None:
        # Longest first so a secret containing another secret is fully removed.
        self._secrets = sorted({s for s in secrets if len(s) >= MIN_SECRET_LEN}, key=len, reverse=True)

    @classmethod
    def from_environment(cls, env: Mapping[str, str] | None = None, extra: Iterable[str] = ()) -> Redactor:
        """Treat the values of secret-looking host environment variables as secrets."""
        source = os.environ if env is None else env
        values = [v for k, v in source.items() if any(h in k.upper() for h in SECRET_ENV_HINTS)]
        return cls([*values, *extra])

    def text(self, value: str) -> str:
        for secret in self._secrets:
            if secret in value:
                value = value.replace(secret, REDACTED)
        for pattern in PATTERNS:
            value = pattern.sub(REDACTED, value)
        return value

    def holds_known_secret(self, data: bytes) -> bool:
        """Whether an actual secret value is in ``data``. Ignores the patterns, which also match made-up test keys."""
        return any(s.encode("utf-8") in data for s in self._secrets)

    def redact_bytes(self, data: bytes) -> bytes:
        try:
            decoded = data.decode("utf-8")
        except UnicodeDecodeError:
            return data if not self._secrets else self._bytes_exact(data)
        return self.text(decoded).encode("utf-8")

    def _bytes_exact(self, data: bytes) -> bytes:
        for secret in self._secrets:
            data = data.replace(secret.encode("utf-8"), REDACTED.encode())
        return data

    def _walk(self, obj: Any) -> Any:
        if isinstance(obj, str):
            return self.text(obj)
        if isinstance(obj, list):
            return [self._walk(v) for v in obj]
        if isinstance(obj, dict):
            return {k: self._walk(v) for k, v in obj.items()}
        return obj

    def event(self, event: TrajectoryEvent) -> TrajectoryEvent:
        data = self._walk(event.model_dump(mode="json"))
        return TRAJECTORY_EVENT_ADAPTER.validate_python(data)
