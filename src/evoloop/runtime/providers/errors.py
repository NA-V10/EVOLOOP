"""Provider error taxonomy."""

from __future__ import annotations


class ProviderError(RuntimeError):
    def __init__(self, message: str, *, retriable: bool = False, status: int | None = None) -> None:
        super().__init__(message)
        self.retriable = retriable
        self.status = status
