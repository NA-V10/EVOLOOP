"""The replay comparison ignores only timing and raw-output fields, and reports any other difference."""

from __future__ import annotations

from evoloop.contracts.enums import RunOutcome
from evoloop.contracts.trajectory import Trajectory
from evoloop.trajectory.replay import VOLATILE_FIELDS, compare_replay
from tests import factories


def with_event(t: Trajectory, i: int, **update: object) -> Trajectory:
    events = list(t.events)
    events[i] = events[i].model_copy(update=update)
    return t.model_copy(update={"events": tuple(events)})


def test_identical_and_volatile_differences_pass() -> None:
    a = factories.trajectory()
    assert compare_replay(a, a).identical
    b = with_event(a, 5, duration_ms=999.0, output_ref="sha256:" + "9" * 64, ts=factories.ts(100))
    b = with_event(b, 8, report_ref="sha256:" + "8" * 64)
    assert compare_replay(a, b).identical
    assert {"trajectory_id", "ts", "duration_ms", "output_ref", "report_ref"} == VOLATILE_FIELDS


def test_any_other_difference_is_reported() -> None:
    a = factories.trajectory()
    cases = {
        "tool arguments": with_event(a, 4, arguments_preview='{"path": "other.py"}'),
        "rationale": with_event(a, 3, rationale="Something else."),
        "exit code": with_event(a, 5, exit_code=1),
        "test counts": with_event(a, 8, passed=3),
        "edit": with_event(a, 6, diff_ref="sha256:" + "7" * 64),
        "usage": with_event(a, 11, cost_usd=0.5),
        "outcome": with_event(a, 14, outcome=RunOutcome.AGENT_ERROR),
    }
    for name, b in cases.items():
        result = compare_replay(a, b)
        assert not result.identical and result.first_difference is not None, name
    shorter = a.model_copy(update={"events": a.events[:-1], "ended_at": None, "outcome": None})
    assert compare_replay(a, shorter).detail == "event counts differ"
    assert not compare_replay(a, a.model_copy(update={"cost_usd": 9.0})).identical
