"""The outage breaker and the tagged spend ledger."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from evoloop.runtime.outage import OutageBreaker, OutageError
from evoloop.runtime.sandbox.base import SandboxError
from evoloop.runtime.spend import BudgetExhaustedError, SpendLedger, spending_on


class Scripted:
    """Raises or returns the next outcome, as a provider or as a sandbox factory."""

    def __init__(self, *outcomes: Any) -> None:
        self.outcomes = list(outcomes)

    async def complete(self, request: Any) -> Any:
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out

    async def create(self, repo_tar: bytes, label: str) -> Any:
        return await self.complete(None)


async def attempt(call: Any) -> None:
    """A failure, as the agent loop sees it: anything but an outage."""
    with pytest.raises((RuntimeError, SandboxError)) as info:
        await call
    assert not isinstance(info.value, OutageError)


def test_only_failures_in_a_row_count_and_kinds_are_separate() -> None:
    async def main() -> None:
        breaker = OutageBreaker(3)
        down = RuntimeError("503")
        provider = breaker.provider(Scripted(down, down, "ok", down, down, down))  # type: ignore[arg-type]
        for _ in range(2):
            await attempt(provider.complete(None))  # type: ignore[arg-type]
        assert await provider.complete(None) == "ok"  # type: ignore[arg-type,comparison-overlap]
        for _ in range(2):
            await attempt(provider.complete(None))  # type: ignore[arg-type]
        boxes = breaker.sandboxes(Scripted("box", SandboxError("docker"), SandboxError("docker")))  # type: ignore[arg-type]
        assert await boxes.create(b"", "x") == "box"
        await attempt(boxes.create(b"", "x"))
        breaker.check()  # two of each kind is not an outage
        await attempt(provider.complete(None))  # type: ignore[arg-type]
        with pytest.raises(OutageError, match=r"model provider unavailable.*503"):
            await boxes.create(b"", "x")

    asyncio.run(main())


def test_an_exhausted_budget_is_an_outage_at_once() -> None:
    breaker = OutageBreaker(3)
    provider = breaker.provider(Scripted(BudgetExhaustedError("refusing")))  # type: ignore[arg-type]
    asyncio.run(attempt(provider.complete(None)))  # type: ignore[arg-type]
    with pytest.raises(OutageError, match="refusing"):
        breaker.check()
    with pytest.raises(ValueError, match="at least 1"):
        OutageBreaker(0)


def record(ledger: SpendLedger, usd: float) -> None:
    ledger.record(kind="k", ref="r", model_id="m", cost_usd=usd, prompt_tokens=1, completion_tokens=1)


def test_spending_is_summed_by_tag_across_processes_and_old_entries(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    one, two = SpendLedger(path, 1.0), SpendLedger(path, 1.0)
    record(one, 0.01)  # untagged, like every entry before M8
    with spending_on("s.b4/g1/train"):
        record(one, 0.02)
        with spending_on("s.b4/g1/test"):
            record(two, 0.04)
        record(two, 0.08)
    record(two, 0.16)
    for ledger in (one, two, SpendLedger(path, 1.0)):
        assert ledger.spent() == pytest.approx(0.31)
        assert ledger.spent_on("s.b4/") == pytest.approx({"s.b4/g1/train": 0.10, "s.b4/g1/test": 0.04})
        assert ledger.spent_on("s.b") != {} and ledger.spent_on("other/") == {}
    entries = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert "tag" not in entries[0] and entries[1]["tag"] == "s.b4/g1/train"


def test_a_line_another_process_is_still_writing_is_read_once_when_complete(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    ledger = SpendLedger(path, 1.0)
    record(ledger, 0.01)
    line = json.dumps({"cost_usd": 0.02, "tag": "t/x"})
    with path.open("ab") as fh:
        fh.write(line[:12].encode())
        fh.flush()
        assert ledger.spent() == pytest.approx(0.01)
        fh.write(line[12:].encode() + b"\n")
    assert ledger.spent() == pytest.approx(0.03) and ledger.spent() == pytest.approx(0.03)
    path.write_bytes(line.encode() + b"\n")  # replaced by a shorter file: read from the start
    assert ledger.spent() == pytest.approx(0.02)
