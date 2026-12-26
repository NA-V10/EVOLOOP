"""Per-run budget guard: steps, tokens, USD and wall-clock (ExecutionLimits)."""

from __future__ import annotations

import time
from collections.abc import Callable

from evoloop.contracts.model import Usage
from evoloop.contracts.task import ExecutionLimits


class BudgetGuard:
    def __init__(self, limits: ExecutionLimits, monotonic: Callable[[], float] = time.monotonic) -> None:
        self.limits = limits
        self._now = monotonic
        self._start = monotonic()
        self.steps = 0
        self.usage = Usage()
        self.cost_usd = 0.0

    def add_step(self) -> None:
        self.steps += 1

    def add_usage(self, usage: Usage, cost_usd: float) -> None:
        self.usage = self.usage + usage
        self.cost_usd += cost_usd

    @property
    def elapsed_s(self) -> float:
        return self._now() - self._start

    def remaining_wall_s(self) -> float:
        return max(0.0, self.limits.wall_seconds - self.elapsed_s)

    def exceeded(self) -> str | None:
        """Reason the run must stop, or None."""
        if self.steps >= self.limits.max_steps:
            return f"step limit reached ({self.steps}/{self.limits.max_steps})"
        if self.usage.total_tokens >= self.limits.max_tokens:
            return f"token limit reached ({self.usage.total_tokens}/{self.limits.max_tokens})"
        if self.cost_usd >= self.limits.max_usd > 0:
            return f"cost limit reached (${self.cost_usd:.4f}/${self.limits.max_usd:.4f})"
        if self.elapsed_s >= self.limits.wall_seconds:
            return f"wall-clock limit reached ({self.elapsed_s:.0f}s/{self.limits.wall_seconds}s)"
        return None

    def command_timeout(self) -> float:
        """Per-command timeout, never beyond the remaining wall-clock budget (at least 1 s)."""
        return max(1.0, min(float(self.limits.command_timeout_seconds), self.remaining_wall_s()))
