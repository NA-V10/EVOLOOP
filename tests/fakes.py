"""Test doubles for the runtime: an in-memory sandbox and helpers for scripted model replies."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from collections.abc import Sequence
from typing import Any

from evoloop.contracts.model import ToolCallRequest
from evoloop.runtime.providers.fake import FakeRule
from evoloop.runtime.sandbox.base import DirEntry, ExecResult, FileWrite, SandboxPathError
from evoloop.runtime.tools import unified_diff

PASS = ExecResult(0, "3 passed in 0.01s", "", 5.0, False)
FAIL = ExecResult(1, "FAILED tests/test_x.py::test_a\n1 failed, 2 passed in 0.02s", "", 5.0, False)


def call(
    name: str, call_id: str | None = None, rationale: str | None = "Needed for the task.", **args: Any
) -> ToolCallRequest:
    payload = dict(args)
    if rationale is not None:
        payload["rationale"] = rationale
    digest = hashlib.sha256(json.dumps([name, payload], sort_keys=True).encode()).hexdigest()[:10]
    return ToolCallRequest(call_id=call_id or f"c-{name}-{digest}", name=name, arguments=payload)


def tool_reply(*calls: ToolCallRequest, content: str = "") -> FakeRule:
    return FakeRule(content=content, tool_calls=calls, finish_reason="tool_calls")


def text_reply(content: str) -> FakeRule:
    return FakeRule(content=content)


class FakeSandbox:
    """In-memory workspace. Tests set ``test_results`` (consumed per visible-test run) and ``command_results``."""

    def __init__(self, files: dict[str, str], test_command: Sequence[str] | None = None) -> None:
        self.base = dict(files)
        self.files = dict(files)
        self.test_command = tuple(test_command) if test_command else None
        self.test_results: list[ExecResult] = []
        self.command_results: dict[tuple[str, ...], ExecResult] = {}
        self.executed: list[tuple[str, ...]] = []
        self.closed = False

    @property
    def image_id(self) -> str | None:
        return "sha256:" + "0" * 64

    async def exec(
        self, argv: Sequence[str], *, timeout_s: float, stdin: bytes | None = None, cwd: str = "/workspace"
    ) -> ExecResult:
        argv = tuple(argv)
        self.executed.append(argv)
        if self.test_command is not None and argv == self.test_command:
            return self.test_results.pop(0) if self.test_results else PASS
        if argv in self.command_results:
            return self.command_results[argv]
        if "diff" in argv and "--cached" in argv:
            parts = []
            for path in sorted(set(self.files) | set(self.base)):
                if self.files.get(path) != self.base.get(path):
                    parts.append(unified_diff(FileWrite(path, self.base.get(path), self.files.get(path, "")))[0])
            return ExecResult(0, "".join(parts), "", 1.0, False)
        return ExecResult(0, "", "", 1.0, False)

    def _check(self, path: str) -> str:
        if path.startswith("/") or ".." in path.split("/"):
            raise SandboxPathError("path escapes the workspace")
        return path.removeprefix("./") or "."

    async def resolve(self, path: str) -> str:
        return self._check(path)

    async def read_text(self, path: str, max_bytes: int) -> tuple[str, bool]:
        p = self._check(path)
        if p not in self.files:
            raise ValueError(f"not a file: {p}")
        return self.files[p][:max_bytes], len(self.files[p]) > max_bytes

    async def write_text(self, path: str, content: str) -> FileWrite:
        p = self._check(path)
        if p.split("/")[0] == ".git":
            raise SandboxPathError("writing inside .git is not allowed")
        old = self.files.get(p)
        self.files[p] = content
        return FileWrite(p, old, content)

    async def replace_once(self, path: str, old: str, new: str) -> FileWrite:
        p = self._check(path)
        text = self.files.get(p)
        if text is None:
            raise ValueError(f"not a file: {p}")
        if text.count(old) != 1:
            raise ValueError(f"old text occurs {text.count(old)} times (must occur exactly once)")
        self.files[p] = text.replace(old, new, 1)
        return FileWrite(p, text, self.files[p])

    async def list_dir(self, path: str, limit: int) -> list[DirEntry]:
        p = self._check(path)
        prefix = "" if p == "." else p.rstrip("/") + "/"
        names: dict[str, DirEntry] = {}
        for f, content in self.files.items():
            if f.startswith(prefix):
                head, _, rest = f[len(prefix) :].partition("/")
                names[head] = DirEntry(head, "dir" if rest else "file", 0 if rest else len(content))
        return [names[n] for n in sorted(names)][:limit]

    async def close(self) -> None:
        self.closed = True


class FakeSandboxFactory:
    def __init__(self, test_command: Sequence[str] | None = None) -> None:
        self.test_command = test_command
        self.created: list[FakeSandbox] = []
        self.test_results: list[ExecResult] = []
        self.command_results: dict[tuple[str, ...], ExecResult] = {}
        self.extra_files: dict[str, str] = {}

    async def create(self, repo_tar: bytes, label: str) -> FakeSandbox:
        files: dict[str, str] = {}
        with tarfile.open(fileobj=io.BytesIO(repo_tar)) as tar:
            for member in tar.getmembers():
                fh = tar.extractfile(member)
                if fh is not None:
                    files[member.name] = fh.read().decode("utf-8")
        files.update(self.extra_files)
        sb = FakeSandbox(files, self.test_command)
        sb.test_results = list(self.test_results)
        sb.command_results = dict(self.command_results)
        self.created.append(sb)
        return sb
