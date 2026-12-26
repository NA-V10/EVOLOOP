"""Agent tool vocabulary, tool calls/results and test summaries."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import JsonValue, StringConstraints

from evoloop.contracts.base import Contract
from evoloop.contracts.ids import ArtifactRef, Identifier, NonNegFloat, NonNegInt, Rationale

ToolName = Literal[
    "list_dir",
    "read_file",
    "search",
    "apply_edit",
    "write_file",
    "run_command",
    "run_tests",
    "git_status",
    "git_diff",
    "invoke_skill",
    "finish",
]
"""The fixed tool registry. Harness evolution can enable/disable and annotate tools, never add new ones."""

TOOL_NAMES: tuple[ToolName, ...] = (
    "list_dir",
    "read_file",
    "search",
    "apply_edit",
    "write_file",
    "run_command",
    "run_tests",
    "git_status",
    "git_diff",
    "invoke_skill",
    "finish",
)


class ToolCall(Contract):
    call_id: Identifier
    tool: ToolName
    arguments: dict[str, JsonValue]
    rationale: Rationale


class ToolResult(Contract):
    call_id: Identifier
    exit_code: int | None = None
    output_preview: Annotated[str, StringConstraints(max_length=2_000)] = ""
    output_ref: ArtifactRef | None = None
    truncated: bool = False
    duration_ms: NonNegFloat = 0.0


class TestSummary(Contract):
    __test__ = False  # not a pytest test class

    passed: NonNegInt = 0
    failed: NonNegInt = 0
    errors: NonNegInt = 0
    skipped: NonNegInt = 0

    @property
    def all_passed(self) -> bool:
        return self.failed == 0 and self.errors == 0 and self.passed > 0
