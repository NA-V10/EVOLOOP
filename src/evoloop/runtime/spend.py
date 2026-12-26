"""Cumulative spend across runs, with a hard budget cap.

``BudgetGuard`` limits a single run. This ledger limits all real-provider spending together. Before a call or run,
``ensure_room`` refuses it unless its worst-case cost still fits the budget; afterwards, ``record`` appends what it
actually cost (from provider-reported token usage, priced with the model config's pricing).

The ledger is an append-only JSONL file. Costs are estimates from token counts and published prices, so the
provider's invoice is the final word. Keep the cap a little below the real budget.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path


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
