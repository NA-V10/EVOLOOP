"""Golden trajectories: small hand-built runs, each exhibiting known behaviour, with the findings the deterministic
extractors must produce (M3 exit criterion). Built with :class:`Run`, which numbers events and keeps them valid."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from evoloop.contracts.enums import Attribution, FailureCategory, RunOutcome, RunPurpose, Workload
from evoloop.contracts.events import (
    ErrorEncountered,
    FileModified,
    PlanCreated,
    PolicyViolation,
    TaskCompleted,
    TaskReceived,
    TestExecuted,
    TestResultReceived,
    ToolInvoked,
    ToolResponseReceived,
    ToolSelected,
    TrajectoryEvent,
)
from evoloop.contracts.ids import new_id
from evoloop.contracts.model import Usage
from evoloop.contracts.task import RepositoryRef
from evoloop.contracts.tools import TestSummary
from evoloop.contracts.trajectory import Trajectory
from evoloop.trajectory.artifacts import InMemoryArtifactStore
from tests import factories

CMD = ("python", "-m", "pytest", "-q")


@dataclass
class Run:
    task_id: str = "golden-task"
    purpose: RunPurpose = RunPurpose.TRAIN
    artifacts: InMemoryArtifactStore = field(default_factory=InMemoryArtifactStore)
    tid: str = field(default_factory=new_id)
    events: list[TrajectoryEvent] = field(default_factory=list)
    calls: int = 0

    def _add(self, cls: type[Any], **kw: Any) -> Run:
        self.events.append(cls(trajectory_id=self.tid, seq=len(self.events), ts=factories.ts(len(self.events)), **kw))
        return self

    def start(self) -> Run:
        self._add(TaskReceived, task_id=self.task_id, agent_version_hash=factories.H)
        return self._add(PlanCreated, steps=("Read", "Fix", "Test"))

    def call(self, tool: str, **args: Any) -> Run:
        self.calls += 1
        cid = f"c{self.calls}"
        self._add(ToolSelected, call_id=cid, tool=tool, rationale="Needed for the plan.")
        self._add(ToolInvoked, call_id=cid, tool=tool, arguments_preview=json.dumps(args, sort_keys=True))
        return self._add(ToolResponseReceived, call_id=cid, exit_code=0)

    def read(self, path: str) -> Run:
        return self.call("read_file", path=path)

    def edit(self, path: str, old: str = "a", new: str = "b", tool: str = "apply_edit", removed: int = 1) -> Run:
        self.call(tool, path=path)
        diff = f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-{old}\n+{new}\n"
        ref = self.artifacts.put(diff.encode(), "text/x-diff")
        return self._add(FileModified, path=path, diff_ref=ref, lines_added=1, lines_removed=removed)

    def test(self, passed: int, failed: int = 0, errors: int = 0) -> Run:
        self.call("run_tests")
        self._add(TestExecuted, command=CMD)
        return self._add(TestResultReceived, passed=passed, failed=failed, errors=errors)

    def error(self, source: str, message: str) -> Run:
        return self._add(ErrorEncountered, source=source, message=message)

    def violation(self) -> Run:
        return self._add(PolicyViolation, call_id="cv", rule="shell_or_wrapper", detail="bash -c ...")

    def build(self, outcome: RunOutcome = RunOutcome.FINISHED) -> Trajectory:
        self._add(TaskCompleted, outcome=outcome)
        results = [e for e in self.events if isinstance(e, TestResultReceived)]
        last = results[-1] if results else None
        return Trajectory(
            trajectory_id=self.tid,
            task_id=self.task_id,
            agent_version_hash=factories.H,
            model_config_hashes={Workload.CODER: factories.H},
            purpose=self.purpose,
            seed=0,
            repository=RepositoryRef(name="golden", commit="0000001"),
            limits=factories.limits(),
            started_at=factories.ts(0),
            ended_at=factories.ts(len(self.events)),
            outcome=outcome,
            visible_tests=None
            if last is None
            else TestSummary(passed=last.passed, failed=last.failed, errors=last.errors),
            usage=Usage(prompt_tokens=100, completion_tokens=10),
            events=tuple(self.events),
        )


@dataclass(frozen=True)
class Golden:
    name: str
    trajectory: Trajectory
    expected: frozenset[tuple[str, FailureCategory | None, Attribution]]
    graded: bool | None = None
    tags: tuple[str, ...] = ()
    artifacts: InMemoryArtifactStore | None = None


M, E, A = Attribution.MODEL, Attribution.ENVIRONMENT, Attribution.AMBIGUOUS_TASK
C = FailureCategory


def goldens() -> list[Golden]:
    g: list[Golden] = []

    def add(
        name: str,
        run: Run,
        outcome: RunOutcome,
        expected: set[tuple[str, C | None, Attribution]],
        graded: bool | None = None,
        tags: tuple[str, ...] = (),
        artifacts: bool = False,
    ) -> None:
        g.append(
            Golden(name, run.build(outcome), frozenset(expected), graded, tags, run.artifacts if artifacts else None)
        )

    add(
        "clean_success",
        Run().start().read("m.py").edit("m.py").test(5),
        RunOutcome.FINISHED,
        {("graded_success", None, M)},
        graded=True,
    )
    add(
        "unverified_finish",
        Run().start().read("m.py").test(4, 1).edit("m.py"),
        RunOutcome.FINISHED,
        {("unverified_finish", C.TEST_INTERPRETATION, M)},
    )
    add(
        "finished_with_failing_tests",
        Run().start().read("m.py").edit("m.py").test(4, 1),
        RunOutcome.FINISHED,
        {("finished_with_failing_tests", C.TEST_INTERPRETATION, M)},
    )
    add(
        "incomplete_fix",
        Run().start().read("m.py").edit("m.py").test(5),
        RunOutcome.FINISHED,
        {("graded_failure_visible_pass", C.INCORRECT_MODIFICATION, M)},
        graded=False,
    )
    add("no_edit", Run().start().read("m.py").test(5), RunOutcome.FINISHED, {("no_edit", C.PLANNING, M)}, graded=False)
    add(
        "repeated_tool_call",
        Run().start().read("m.py").read("m.py").read("m.py").edit("m.py").test(5),
        RunOutcome.FINISHED,
        {("repeated_tool_call", C.INEFFICIENT_WORKFLOW, M), ("graded_success", None, M)},
        graded=True,
    )
    add(
        "edited_unread_file",
        Run().start().edit("m.py").test(5),
        RunOutcome.FINISHED,
        {("edited_unread_file", C.REPO_UNDERSTANDING, M)},
    )
    add(
        "new_file_is_not_unread",
        Run().start().edit("new.py", tool="write_file", removed=0).test(5),
        RunOutcome.FINISHED,
        set(),
    )
    add(
        "edit_revert_oscillation",
        Run().start().read("m.py").edit("m.py", "a", "b").edit("m.py", "b", "a").edit("m.py", "a", "c").test(5),
        RunOutcome.FINISHED,
        {("edit_revert_oscillation", C.INCORRECT_MODIFICATION, M)},
        artifacts=True,
    )
    add(
        "budget_exhausted",
        Run().start().read("m.py").read("n.py"),
        RunOutcome.BUDGET_EXCEEDED,
        {("budget_exhausted", C.INEFFICIENT_WORKFLOW, M)},
    )
    add(
        "tool_misuse",
        Run()
        .start()
        .violation()
        .error("agent", "invalid call to 'apply_edit': a non-empty 'rationale' argument is required")
        .read("m.py")
        .edit("m.py")
        .test(5),
        RunOutcome.FINISHED,
        {("policy_violation", C.TOOL_SELECTION, M), ("invalid_tool_call", C.TOOL_SELECTION, M)},
    )
    add(
        "no_plan",
        Run().start().error("agent", "no parseable plan was produced"),
        RunOutcome.AGENT_ERROR,
        {("no_plan", C.PLANNING, M)},
    )
    add(
        "agent_error",
        Run().start().error("agent", "3 consecutive replies without a tool call"),
        RunOutcome.AGENT_ERROR,
        {("agent_error_outcome", C.TOOL_SELECTION, M)},
    )
    add(
        "safety_stop",
        Run().start().violation().violation().violation(),
        RunOutcome.SAFETY_STOP,
        {("policy_violation", C.TOOL_SELECTION, M), ("safety_stop", C.TOOL_SELECTION, M)},
    )
    # ---- environment faults: nothing may be attributed to the model
    add(
        "sandbox_failure",
        Run().start().error("sandbox", "sandbox creation failed: docker: no space left"),
        RunOutcome.ENV_ERROR,
        {("sandbox_error", C.OTHER, E), ("env_outcome", C.OTHER, E)},
    )
    add(
        "provider_failure_masks_model_findings",
        Run().start().read("m.py").edit("m.py").error("provider", "HTTP 503 after 3 retries"),
        RunOutcome.ENV_ERROR,
        {("provider_error", C.OTHER, E), ("env_outcome", C.OTHER, E)},
    )
    add(
        "provider_error_then_unverified_finish",
        Run().start().error("provider", "HTTP 429").read("m.py").test(4, 1).edit("m.py"),
        RunOutcome.FINISHED,
        {("provider_error", C.OTHER, E), ("unverified_finish", C.TEST_INTERPRETATION, E)},
    )
    add(
        "flaky_tests",
        Run().start().read("m.py").test(4, 1).test(5).test(4, 1),
        RunOutcome.FINISHED,
        {
            ("flaky_tests", C.OTHER, E),
            ("finished_with_failing_tests", C.TEST_INTERPRETATION, E),
            ("repeated_tool_call", C.INEFFICIENT_WORKFLOW, E),
        },
    )
    # ---- ambiguous task
    add(
        "ambiguous_task",
        Run().start().read("m.py").edit("m.py").test(4, 1),
        RunOutcome.FINISHED,
        {("finished_with_failing_tests", C.TEST_INTERPRETATION, A)},
        tags=("under_specified",),
    )
    return g
