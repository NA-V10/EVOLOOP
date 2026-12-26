"""Sandbox interface used by the tool layer. Implementations: DockerSandbox (real), test fakes (unit tests)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

WORKSPACE = "/workspace"
HARNESS_GIT = ("git", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false")
"""Git as invoked by the harness itself: repository hooks and fsmonitor commands are never executed."""


class SandboxError(RuntimeError):
    """Infrastructure failure (Docker unavailable, container died, host-side timeout). Maps to ENV_ERROR."""


class SandboxPathError(ValueError):
    """A path escapes the workspace or is otherwise not permitted. Maps to a policy violation."""


@dataclass(frozen=True)
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: float
    timed_out: bool
    stdout_truncated_bytes: int = 0
    stderr_truncated_bytes: int = 0

    @property
    def truncated(self) -> bool:
        return self.stdout_truncated_bytes > 0 or self.stderr_truncated_bytes > 0


@dataclass(frozen=True)
class DirEntry:
    name: str
    kind: Literal["file", "dir", "symlink", "other"]
    size: int


@dataclass(frozen=True)
class FileWrite:
    path: str
    old: str | None
    """Previous content, or None if the file did not exist."""
    new: str


@runtime_checkable
class Sandbox(Protocol):
    @property
    def image_id(self) -> str | None: ...

    async def exec(
        self, argv: Sequence[str], *, timeout_s: float, stdin: bytes | None = None, cwd: str = WORKSPACE
    ) -> ExecResult: ...

    async def resolve(self, path: str) -> str:
        """Workspace-relative canonical path (symlinks resolved inside the sandbox); raises SandboxPathError."""
        ...

    async def read_text(self, path: str, max_bytes: int) -> tuple[str, bool]:
        """(content, truncated)."""
        ...

    async def write_text(self, path: str, content: str) -> FileWrite: ...

    async def replace_once(self, path: str, old: str, new: str) -> FileWrite:
        """Replace exactly one occurrence of ``old``; raises ValueError if it occurs 0 or >1 times."""
        ...

    async def list_dir(self, path: str, limit: int) -> list[DirEntry]: ...

    async def close(self) -> None: ...


@runtime_checkable
class SandboxFactory(Protocol):
    async def create(self, repo_tar: bytes, label: str) -> Sandbox: ...


async def final_patch(sandbox: Sandbox) -> tuple[str, bool]:
    """(unified diff of all workspace changes against the base commit, truncated?).

    Harness-side git with hooks and fsmonitor disabled. A truncated diff is unusable and must not be graded.
    """
    await sandbox.exec((*HARNESS_GIT, "add", "-A"), timeout_s=60)
    res = await sandbox.exec((*HARNESS_GIT, "diff", "--cached", "--binary", "HEAD"), timeout_s=60)
    if res.exit_code != 0:
        raise SandboxError(f"git diff failed: {res.stderr.strip()[:500]}")
    return str(res.stdout), bool(res.truncated)
