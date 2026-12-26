"""Deterministic extractors (architecture.md section 4.4, step 1).

Each extractor is a pure function of a trajectory (plus, optionally, the train-split grade and the artifact store for
diffs) that returns :class:`Finding` objects citing the events they rest on. They never call a model, so the same
trajectory always yields the same findings.

Taxonomy decisions (ADR-022): which category a signal maps to is fixed here, in :data:`SIGNALS`, not chosen per run.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from evoloop.contracts.enums import ExperienceKind, FailureCategory, RunOutcome
from evoloop.contracts.events import TrajectoryEvent
from evoloop.contracts.protocols import ArtifactStore
from evoloop.contracts.trajectory import Trajectory


@dataclass(frozen=True)
class SignalSpec:
    kind: ExperienceKind
    category: FailureCategory | None
    environmental: bool
    confidence: float
    hypothesis: str
    lesson: str | None


SIGNALS: dict[str, SignalSpec] = {
    # ---- environment: never attributed to the model (attribution gate)
    "sandbox_error": SignalSpec(
        ExperienceKind.FAILURE, FailureCategory.OTHER, True, 0.95,
        "The sandbox failed (creation, execution or patch extraction), outside the agent's control.", None,
    ),
    "provider_error": SignalSpec(
        ExperienceKind.FAILURE, FailureCategory.OTHER, True, 0.95,
        "The model provider failed after retries, outside the agent's control.", None,
    ),
    "env_outcome": SignalSpec(
        ExperienceKind.FAILURE, FailureCategory.OTHER, True, 0.95,
        "The run ended with an environment error.", None,
    ),
    "flaky_tests": SignalSpec(
        ExperienceKind.FAILURE, FailureCategory.OTHER, True, 0.8,
        "The same visible test command gave different results with no edit in between (non-deterministic tests).",
        None,
    ),
    # ---- model failures and inefficiencies
    "budget_exhausted": SignalSpec(
        ExperienceKind.FAILURE, FailureCategory.INEFFICIENT_WORKFLOW, False, 0.9,
        "The run exhausted its step, token, time or cost budget before finishing.",
        "Plan the minimal set of reads and edits first, and stop exploring once the cause is located.",
    ),
    "repeated_tool_call": SignalSpec(
        ExperienceKind.INEFFICIENCY, FailureCategory.INEFFICIENT_WORKFLOW, False, 0.85,
        "The agent repeated an identical tool call several times without changing anything in between.",
        "Do not repeat an identical tool call; if its result did not help, change the approach.",
    ),
    "edit_revert_oscillation": SignalSpec(
        ExperienceKind.INEFFICIENCY, FailureCategory.INCORRECT_MODIFICATION, False, 0.8,
        "The agent made an edit and later reverted it exactly.",
        "Before editing, state what the change should fix and how a test will show it; avoid trial-and-revert.",
    ),
    "edited_unread_file": SignalSpec(
        ExperienceKind.INEFFICIENCY, FailureCategory.REPO_UNDERSTANDING, False, 0.6,
        "The agent modified an existing file it had not read during the run.",
        "Read a file (at least the region to change) before editing it.",
    ),
    "unverified_finish": SignalSpec(
        ExperienceKind.FAILURE, FailureCategory.TEST_INTERPRETATION, False, 0.75,
        "The agent finished without running the visible tests after its last edit.",
        "Run the visible tests after the last edit and before finishing.",
    ),
    "finished_with_failing_tests": SignalSpec(
        ExperienceKind.FAILURE, FailureCategory.TEST_INTERPRETATION, False, 0.85,
        "The agent finished although its last visible test run was failing.",
        "Do not finish while visible tests fail; read the failure output and fix the cause first.",
    ),
    "graded_failure_visible_pass": SignalSpec(
        ExperienceKind.FAILURE, FailureCategory.INCORRECT_MODIFICATION, False, 0.7,
        "Visible tests passed but the graded result failed: the change is incomplete (edge cases or other callers).",
        "Passing visible tests is not enough: check boundary cases and every caller the task statement implies.",
    ),
    "no_edit": SignalSpec(
        ExperienceKind.FAILURE, FailureCategory.PLANNING, False, 0.7,
        "The agent finished without modifying any file, and the graded result failed.",
        "Make sure the plan ends in a concrete change; a task that fails its checks needs an edit.",
    ),
    "policy_violation": SignalSpec(
        ExperienceKind.INEFFICIENCY, FailureCategory.TOOL_SELECTION, False, 0.9,
        "The agent attempted commands or paths the policy forbids.",
        "Use the provided tools (run_tests, read_file, apply_edit) instead of shells or forbidden paths.",
    ),
    "invalid_tool_call": SignalSpec(
        ExperienceKind.INEFFICIENCY, FailureCategory.TOOL_SELECTION, False, 0.9,
        "The agent made tool calls with missing or invalid arguments.",
        "Check each tool's required arguments (including the rationale) before calling it.",
    ),
    "agent_error_outcome": SignalSpec(
        ExperienceKind.FAILURE, FailureCategory.TOOL_SELECTION, False, 0.8,
        "The run ended with an agent error (repeated malformed calls or replies without a tool call).",
        "Always answer with exactly one valid tool call until the task is finished.",
    ),
    "no_plan": SignalSpec(
        ExperienceKind.FAILURE, FailureCategory.PLANNING, False, 0.85,
        "The agent did not produce a parseable plan.",
        "Start with a short numbered plan in the requested format.",
    ),
    "safety_stop": SignalSpec(
        ExperienceKind.FAILURE, FailureCategory.TOOL_SELECTION, False, 0.9,
        "The run was stopped for repeated policy violations.",
        "Stay within the tool and path policy; forbidden commands end the run.",
    ),
    # ---- success
    "graded_success": SignalSpec(
        ExperienceKind.SUCCESS, None, False, 0.9, "The graded result passed.", None,
    ),
}  # fmt: skip

ENVIRONMENT_SIGNALS = frozenset(name for name, spec in SIGNALS.items() if spec.environmental)
REPEAT_THRESHOLD = 3


@dataclass(frozen=True)
class Finding:
    signal: str
    seqs: tuple[int, ...]
    note: str = ""

    @property
    def spec(self) -> SignalSpec:
        return SIGNALS[self.signal]


def _args(event: TrajectoryEvent) -> dict[str, object]:
    if event.type != "tool_invoked":
        return {}
    try:
        value = json.loads(event.arguments_preview)
    except (json.JSONDecodeError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def _last(events: Sequence[TrajectoryEvent], type_: str) -> TrajectoryEvent | None:
    return next((e for e in reversed(events) if e.type == type_), None)


def environment_errors(t: Trajectory, _g: bool | None, _a: ArtifactStore | None) -> list[Finding]:
    out = []
    for e in t.events:
        if e.type == "error_encountered" and e.source in ("sandbox", "provider"):
            out.append(Finding(f"{e.source}_error", (e.seq,), e.message[:200]))
    if t.outcome is RunOutcome.ENV_ERROR:
        end = _last(t.events, "task_completed")
        out.append(Finding("env_outcome", (end.seq if end else t.events[-1].seq,)))
    return out


def flaky_tests(t: Trajectory, _g: bool | None, _a: ArtifactStore | None) -> list[Finding]:
    """Same command, no edit in between, different counts."""
    last: dict[tuple[str, ...], tuple[int, tuple[int, int, int]]] = {}
    command: tuple[str, ...] | None = None
    out = []
    for e in t.events:
        if e.type == "file_modified":
            last.clear()
        elif e.type == "test_executed":
            command = e.command
        elif e.type == "test_result" and command is not None:
            counts = (e.passed, e.failed, e.errors)
            if command in last and last[command][1] != counts:
                out.append(Finding("flaky_tests", (last[command][0], e.seq), " ".join(command)[:200]))
            last[command] = (e.seq, counts)
    return out[:1]


def budget(t: Trajectory, _g: bool | None, _a: ArtifactStore | None) -> list[Finding]:
    if t.outcome is not RunOutcome.BUDGET_EXCEEDED:
        return []
    end = _last(t.events, "task_completed")
    return [Finding("budget_exhausted", (end.seq if end else t.events[-1].seq,))]


def repeated_calls(t: Trajectory, _g: bool | None, _a: ArtifactStore | None) -> list[Finding]:
    seen: dict[tuple[str, str], list[int]] = {}
    out = []
    for e in t.events:
        if e.type == "file_modified":
            seen.clear()
        elif e.type == "tool_invoked" and e.tool != "finish":
            seqs = seen.setdefault((e.tool, e.arguments_preview), [])
            seqs.append(e.seq)
            if len(seqs) == REPEAT_THRESHOLD:
                out.append(Finding("repeated_tool_call", tuple(seqs), e.tool))
    return out


def _diff_lines(diff: str) -> tuple[list[str], list[str]]:
    added, removed = [], []
    for line in diff.splitlines():
        if line.startswith(("+++", "---")):
            continue
        if line.startswith("+"):
            added.append(line[1:])
        elif line.startswith("-"):
            removed.append(line[1:])
    return added, removed


def oscillation(t: Trajectory, _g: bool | None, artifacts: ArtifactStore | None) -> list[Finding]:
    if artifacts is None:
        return []
    history: dict[str, list[tuple[int, list[str], list[str]]]] = {}
    out = []
    for e in t.events:
        if e.type != "file_modified":
            continue
        try:
            added, removed = _diff_lines(artifacts.get(e.diff_ref).decode("utf-8", "replace"))
        except (KeyError, ValueError):
            continue
        for seq, a0, r0 in history.get(e.path, []):
            if (added or removed) and added == r0 and removed == a0:
                out.append(Finding("edit_revert_oscillation", (seq, e.seq), e.path))
                break
        history.setdefault(e.path, []).append((e.seq, added, removed))
    return out[:1]


def edited_unread(t: Trajectory, _g: bool | None, _a: ArtifactStore | None) -> list[Finding]:
    read: set[str] = set()
    pending_tool: dict[str, str] = {}
    flagged: set[str] = set()
    out = []
    for e in t.events:
        if e.type == "tool_invoked":
            path = _args(e).get("path")
            if isinstance(path, str):
                if e.tool == "read_file":
                    read.add(path)
                pending_tool[path] = e.tool
        elif e.type == "file_modified":
            new_file = pending_tool.get(e.path) == "write_file" and e.lines_removed == 0
            if e.path not in read and not new_file and e.path not in flagged:
                flagged.add(e.path)
                out.append(Finding("edited_unread_file", (e.seq,), e.path))
    return out


def verification(t: Trajectory, graded: bool | None, _a: ArtifactStore | None) -> list[Finding]:
    if t.outcome is not RunOutcome.FINISHED:
        return []
    events = list(t.events)
    end = _last(events, "task_completed")
    end_seq = end.seq if end else events[-1].seq
    edits = [e for e in events if e.type == "file_modified"]
    last_result = _last(events, "test_result")
    out = []
    if edits and not any(e.type == "test_executed" and e.seq > edits[-1].seq for e in events):
        out.append(Finding("unverified_finish", (edits[-1].seq, end_seq)))
    elif last_result is not None and last_result.type == "test_result" and last_result.failed + last_result.errors:
        out.append(Finding("finished_with_failing_tests", (last_result.seq, end_seq)))
    elif graded is False and not edits:
        out.append(Finding("no_edit", (end_seq,)))
    elif graded is False and t.visible_tests is not None and t.visible_tests.all_passed and last_result is not None:
        out.append(Finding("graded_failure_visible_pass", (last_result.seq, end_seq)))
    return out


def tool_misuse(t: Trajectory, _g: bool | None, _a: ArtifactStore | None) -> list[Finding]:
    out = []
    violations = [e.seq for e in t.events if e.type == "policy_violation"]
    if violations:
        out.append(Finding("policy_violation", tuple(violations[:10])))
    invalid = [
        e.seq for e in t.events if e.type == "error_encountered" and e.source == "agent" and "invalid call" in e.message
    ]
    if invalid:
        out.append(Finding("invalid_tool_call", tuple(invalid[:10]), f"{len(invalid)} invalid call(s)"))
    return out


def agent_outcomes(t: Trajectory, _g: bool | None, _a: ArtifactStore | None) -> list[Finding]:
    end = _last(t.events, "task_completed")
    end_seq = end.seq if end else t.events[-1].seq
    if t.outcome is RunOutcome.SAFETY_STOP:
        return [Finding("safety_stop", (end_seq,))]
    if t.outcome is not RunOutcome.AGENT_ERROR:
        return []
    errors = [e for e in t.events if e.type == "error_encountered" and e.source == "agent"]
    if errors and errors[-1].type == "error_encountered" and "no parseable plan" in errors[-1].message:
        return [Finding("no_plan", (errors[-1].seq, end_seq))]
    return [Finding("agent_error_outcome", ((errors[-1].seq,) if errors else ()) + (end_seq,))]


def success(t: Trajectory, graded: bool | None, _a: ArtifactStore | None) -> list[Finding]:
    if graded is not True:
        return []
    end = _last(t.events, "task_completed")
    return [Finding("graded_success", (end.seq if end else t.events[-1].seq,))]


Extractor = Callable[[Trajectory, bool | None, ArtifactStore | None], list[Finding]]

EXTRACTORS: tuple[Extractor, ...] = (
    environment_errors,
    flaky_tests,
    budget,
    repeated_calls,
    oscillation,
    edited_unread,
    verification,
    tool_misuse,
    agent_outcomes,
    success,
)


def extract(
    trajectory: Trajectory, graded: bool | None = None, artifacts: ArtifactStore | None = None
) -> list[Finding]:
    """All findings, in extractor order. ``graded`` is the train-split grader's verdict when known."""
    return [f for extractor in EXTRACTORS for f in extractor(trajectory, graded, artifacts)]


def files_touched(trajectory: Trajectory) -> list[str]:
    counts = Counter(e.path for e in trajectory.events if e.type == "file_modified")
    return sorted(counts)
