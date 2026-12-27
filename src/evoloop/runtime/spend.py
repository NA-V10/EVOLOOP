"""Cumulative spend across runs, with a hard budget cap.

``BudgetGuard`` limits a single run. This ledger limits all real-provider spending together. Before a call or run,
``ensure_room`` refuses it unless its worst-case cost still fits the budget; afterwards, ``record`` appends what it
actually cost (from provider-reported token usage, priced with the model config's pricing).

``MeteredProvider`` applies the ledger to every call of a provider (agent runs and learning-plane calls alike): each
call needs room for its worst case (the whole prompt at the prompt price plus ``max_output_tokens``), and its actual
cost is recorded after it returns.

The ledger is an append-only JSONL file. Costs are estimates from token counts and published prices, so the
provider's invoice is the final word. Keep the cap a little below the real budget.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from evoloop.contracts.model import ChatRequest, ChatResponse, ModelConfig
from evoloop.contracts.protocols import ModelProvider

CHARS_PER_TOKEN_FLOOR = 2
"""Worst-case prompt size estimate: at least one token per two characters (real tokenizers average about four)."""


class BudgetExhaustedError(RuntimeError):
    pass


class SpendLedger:
    def __init__(self, path: Path, budget_usd: float) -> None:
        if budget_usd < 0:
            raise ValueError("budget must be non-negative")
        self.path = path
        self.budget_usd = budget_usd

    def spent(self) -> float:
        if not self.path.exists():
            return 0.0
        total = 0.0
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                total += float(json.loads(line)["cost_usd"])
        return total

    def remaining(self) -> float:
        return self.budget_usd - self.spent()

    def ensure_room(self, worst_case_usd: float) -> None:
        spent = self.spent()
        if spent + worst_case_usd > self.budget_usd + 1e-12:
            raise BudgetExhaustedError(
                f"refusing: spent ${spent:.4f} + up to ${worst_case_usd:.4f} for this run would exceed the "
                f"${self.budget_usd:.4f} budget (ledger {self.path})"
            )

    def record(
        self, *, kind: str, ref: str, model_id: str, cost_usd: float, prompt_tokens: int, completion_tokens: int
    ) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": datetime.now(UTC).isoformat(),
            "kind": kind,
            "ref": ref,
            "model_id": model_id,
            "cost_usd": cost_usd,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")


def worst_case_usd(config: ModelConfig, request: ChatRequest) -> float:
    chars = sum(len(m.content) for m in request.messages) + sum(
        len(t.description) + len(json.dumps(t.parameters)) for t in request.tools
    )
    prompt_tokens = chars / CHARS_PER_TOKEN_FLOOR
    return (
        prompt_tokens * config.pricing.usd_per_mtok_prompt
        + config.max_output_tokens * config.pricing.usd_per_mtok_completion
    ) / 1e6


class MeteredProvider:
    """A provider whose every call is checked against, and recorded in, the spend ledger."""

    def __init__(self, inner: ModelProvider, config: ModelConfig, ledger: SpendLedger, kind: str) -> None:
        self.inner = inner
        self.config = config
        self.ledger = ledger
        self.kind = kind

    async def complete(self, request: ChatRequest) -> ChatResponse:
        self.ledger.ensure_room(worst_case_usd(self.config, request))
        response = await self.inner.complete(request)
        self.ledger.record(
            kind=self.kind,
            ref=request.workload.value,
            model_id=self.config.model_id,
            cost_usd=response.cost_usd,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
        )
        return response
