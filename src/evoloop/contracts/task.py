"""What the agent is allowed to see about a task, and the limits it runs under.

``TaskSpec`` deliberately has no field capable of carrying hidden tests, reference solutions or grading
configuration (M0-T12). Sealed task material lives in ``evoloop.evaluation.sealed`` and is not a shared contract.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import AfterValidator, Field, StringConstraints

from evoloop.contracts.base import Contract
from evoloop.contracts.ids import GitSha, Identifier, NonNegFloat, PosInt


def _check_rel_path(path: str) -> str:
    parts = path.split("/")
    if path.startswith("/") or "\\" in path or "\0" in path or ":" in parts[0] or ".." in parts:
        raise ValueError(f"not a safe repository-relative POSIX path: {path!r}")
    return path


RelPath = Annotated[str, StringConstraints(min_length=1, max_length=512), AfterValidator(_check_rel_path)]
"""Repository-relative POSIX path; absolute paths, drive letters, backslashes and '..' segments are rejected."""


class RepositoryRef(Contract):
    name: Identifier
    commit: GitSha


class TaskSpec(Contract):
    """The public task statement given to the agent."""

    schema_version: Literal["task/1"] = "task/1"
    task_id: Identifier
    benchmark: Identifier
    benchmark_version: Annotated[str, StringConstraints(pattern=r"^\d+\.\d+\.\d+$")]
    repository: RepositoryRef
    family: Identifier
    statement_md: Annotated[str, StringConstraints(min_length=1, max_length=20_000)]
    visible_test_command: tuple[str, ...] = Field(min_length=1)
    visible_test_paths: tuple[RelPath, ...] = ()
    tags: tuple[Identifier, ...] = ()


class ExecutionLimits(Contract):
    """Per-run hard limits. Fairness-frozen: identical across all configurations of an experiment."""

    max_steps: Annotated[int, Field(ge=1, le=1_000)]
    max_tokens: PosInt
    wall_seconds: PosInt
    max_usd: NonNegFloat
    command_timeout_seconds: PosInt = 120
