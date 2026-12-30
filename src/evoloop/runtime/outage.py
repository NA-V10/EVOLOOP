"""Stops a long experiment when its environment is down (ADR-027).

A single run turns a provider or sandbox failure into the outcome ``env_error`` and the caller goes on with the next
run. That is right for a glitch and wrong for an outage: with the provider down, the budget spent or Docker stopped,
every following run would fail the same way and fill the experiment with missing results. The breaker counts failures
in a row, per kind; at ``limit`` (at once when the budget is exhausted) the next sandbox request raises
:class:`OutageError`, which no run handles, so the experiment stops and can be resumed later.
"""

from __future__ import annotations

from collections import Counter

from evoloop.contracts.model import ChatRequest, ChatResponse
from evoloop.contracts.protocols import ModelProvider
from evoloop.runtime.sandbox.base import Sandbox, SandboxError, SandboxFactory
from evoloop.runtime.spend import BudgetExhaustedError


class OutageError(RuntimeError):
    """The environment is down: stop here and resume when it is back."""


class OutageBreaker:
    def __init__(self, limit: int = 3) -> None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        self.limit = limit
        self.failures: Counter[str] = Counter()
        self.last: dict[str, str] = {}

    def failed(self, kind: str, exc: Exception) -> None:
        self.failures[kind] += self.limit if isinstance(exc, BudgetExhaustedError) else 1
        self.last[kind] = f"{type(exc).__name__}: {exc}"[:500]

    def ok(self, kind: str) -> None:
        self.failures[kind] = 0

    def check(self) -> None:
        for kind, n in self.failures.items():
            if n >= self.limit:
                raise OutageError(f"{kind} unavailable ({self.last[kind]})")

    def provider(self, inner: ModelProvider) -> ModelProvider:
        return _Provider(inner, self)

    def sandboxes(self, inner: SandboxFactory) -> SandboxFactory:
        return _Sandboxes(inner, self)


class _Provider:
    def __init__(self, inner: ModelProvider, breaker: OutageBreaker) -> None:
        self.inner = inner
        self.breaker = breaker

    async def complete(self, request: ChatRequest) -> ChatResponse:
        try:
            response = await self.inner.complete(request)
        except Exception as exc:
            self.breaker.failed("model provider", exc)
            raise
        self.breaker.ok("model provider")
        return response


class _Sandboxes:
    def __init__(self, inner: SandboxFactory, breaker: OutageBreaker) -> None:
        self.inner = inner
        self.breaker = breaker

    async def create(self, repo_tar: bytes, label: str) -> Sandbox:
        self.breaker.check()
        try:
            sandbox = await self.inner.create(repo_tar, label)
        except SandboxError as exc:
            self.breaker.failed("sandbox", exc)
            raise
        self.breaker.ok("sandbox")
        return sandbox
