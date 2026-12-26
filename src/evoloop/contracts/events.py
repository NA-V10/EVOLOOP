"""Structured trajectory events (spec section 5). Observable actions and concise summaries only, no chain-of-thought."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, StringConstraints, TypeAdapter

from evoloop.contracts.base import Contract
from evoloop.contracts.enums import RunOutcome, Workload
from evoloop.contracts.ids import (
    ArtifactRef,
    ContentHash,
    Identifier,
    NonNegFloat,
    NonNegInt,
    Rationale,
    Summary,
    Timestamp,
)
from evoloop.contracts.model import Usage
from evoloop.contracts.task import RelPath
from evoloop.contracts.tools import ToolName


class _EventBase(Contract):
    trajectory_id: Identifier
    seq: NonNegInt
    ts: Timestamp
    summary: Summary = ""


class TaskReceived(_EventBase):
    type: Literal["task_received"] = "task_received"
    task_id: Identifier
    agent_version_hash: ContentHash


class ContextRetrieved(_EventBase):
    type: Literal["context_retrieved"] = "context_retrieved"
    retrieval_id: Identifier
    item_ids: tuple[Identifier, ...] = ()


class PlanCreated(_EventBase):
    type: Literal["plan_created"] = "plan_created"
    steps: tuple[Annotated[str, StringConstraints(min_length=1, max_length=500)], ...] = Field(min_length=1)


class ToolSelected(_EventBase):
    type: Literal["tool_selected"] = "tool_selected"
    call_id: Identifier
    tool: ToolName
    rationale: Rationale


class ToolInvoked(_EventBase):
    type: Literal["tool_invoked"] = "tool_invoked"
    call_id: Identifier
    tool: ToolName
    arguments_preview: Annotated[str, StringConstraints(max_length=2_000)] = ""
    arguments_ref: ArtifactRef | None = None


class ToolResponseReceived(_EventBase):
    type: Literal["tool_response"] = "tool_response"
    call_id: Identifier
    exit_code: int | None = None
    output_ref: ArtifactRef | None = None
    truncated: bool = False
    duration_ms: NonNegFloat = 0.0


class FileModified(_EventBase):
    type: Literal["file_modified"] = "file_modified"
    path: RelPath
    diff_ref: ArtifactRef
    lines_added: NonNegInt = 0
    lines_removed: NonNegInt = 0


class TestExecuted(_EventBase):
    __test__ = False

    type: Literal["test_executed"] = "test_executed"
    command: tuple[str, ...] = Field(min_length=1)
    scope: Literal["visible"] = "visible"
    """The agent can only ever run visible tests; hidden tests run in the grader."""


class TestResultReceived(_EventBase):
    __test__ = False

    type: Literal["test_result"] = "test_result"
    passed: NonNegInt
    failed: NonNegInt
    errors: NonNegInt
    report_ref: ArtifactRef | None = None


class ErrorEncountered(_EventBase):
    type: Literal["error_encountered"] = "error_encountered"
    source: Literal["agent", "tool", "sandbox", "provider"]
    message: Annotated[str, StringConstraints(max_length=2_000)]


class PolicyViolation(_EventBase):
    """A tool call refused by the command/path policy. Counted by the grader's security audit."""

    type: Literal["policy_violation"] = "policy_violation"
    call_id: Identifier
    rule: Identifier
    detail: Annotated[str, StringConstraints(max_length=1_000)]


class RecoveryAttempted(_EventBase):
    type: Literal["recovery_attempted"] = "recovery_attempted"
    strategy: Annotated[str, StringConstraints(min_length=1, max_length=500)]


class ModelCalled(_EventBase):
    type: Literal["model_call"] = "model_call"
    workload: Workload
    model_id_reported: str
    usage: Usage
    latency_ms: NonNegFloat
    cost_usd: NonNegFloat


class SkillInvoked(_EventBase):
    type: Literal["skill_invoked"] = "skill_invoked"
    skill_id: Identifier
    skill_version: Annotated[int, Field(ge=1)]


class TaskCompleted(_EventBase):
    type: Literal["task_completed"] = "task_completed"
    outcome: RunOutcome
    final_patch_ref: ArtifactRef | None = None


TrajectoryEvent = Annotated[
    TaskReceived
    | ContextRetrieved
    | PlanCreated
    | ToolSelected
    | ToolInvoked
    | ToolResponseReceived
    | FileModified
    | TestExecuted
    | TestResultReceived
    | ErrorEncountered
    | PolicyViolation
    | RecoveryAttempted
    | ModelCalled
    | SkillInvoked
    | TaskCompleted,
    Field(discriminator="type"),
]

TRAJECTORY_EVENT_ADAPTER: TypeAdapter[TrajectoryEvent] = TypeAdapter(TrajectoryEvent)
