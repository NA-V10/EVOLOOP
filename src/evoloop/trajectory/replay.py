"""Comparing a replayed run with its stored original (M2 exit criterion, ADR-016).

A sequential replay serves the recorded model responses in order. In the real sandbox, tool output still varies
between runs (pytest prints wall-clock durations), so a few event fields legitimately differ. Everything else in
every event must be identical: types, order, tool names and arguments, rationales, plans, edits (diff hashes), test
counts, exit codes, model ids, usage, costs, outcome and final patch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from evoloop.contracts.events import TRAJECTORY_EVENT_ADAPTER, TrajectoryEvent
from evoloop.contracts.trajectory import Trajectory

VOLATILE_FIELDS = frozenset({"trajectory_id", "ts", "duration_ms", "output_ref", "report_ref"})
"""Fields allowed to differ: identity, timing, and blobs holding raw tool output (which includes timings)."""


def event_shape(event: TrajectoryEvent) -> dict[str, Any]:
    data: dict[str, Any] = TRAJECTORY_EVENT_ADAPTER.dump_python(event, mode="json")
    return {k: v for k, v in data.items() if k not in VOLATILE_FIELDS}


@dataclass(frozen=True)
class ReplayComparison:
    identical: bool
    original_events: int
    replayed_events: int
    first_difference: int | None
    """Index of the first differing event, or None."""
    detail: str

    def as_dict(self) -> dict[str, object]:
        return {
            "identical": self.identical,
            "original_events": self.original_events,
            "replayed_events": self.replayed_events,
            "first_difference": self.first_difference,
            "detail": self.detail,
        }


def compare_replay(original: Trajectory, replayed: Trajectory) -> ReplayComparison:
    a = [event_shape(e) for e in original.events]
    b = [event_shape(e) for e in replayed.events]
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            keys = sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))
            return ReplayComparison(False, len(a), len(b), i, f"event {i} ({x.get('type')}) differs in {keys}")
    if len(a) != len(b):
        return ReplayComparison(False, len(a), len(b), min(len(a), len(b)), "event counts differ")
    checks = {
        "outcome": (original.outcome, replayed.outcome),
        "final_patch_ref": (original.final_patch_ref, replayed.final_patch_ref),
        "usage": (original.usage, replayed.usage),
        "cost_usd": (original.cost_usd, replayed.cost_usd),
        "visible_tests": (original.visible_tests, replayed.visible_tests),
    }
    bad = [name for name, (x, y) in checks.items() if x != y]
    if bad:
        return ReplayComparison(False, len(a), len(b), None, f"trajectory fields differ: {bad}")
    return ReplayComparison(True, len(a), len(b), None, "")
