"""DockerSandbox file operations, confinement and patch extraction against the real sandbox image."""

from __future__ import annotations

import pytest

from evoloop.runtime.sandbox.base import HARNESS_GIT, SandboxPathError, final_patch
from evoloop.runtime.sandbox.docker import DockerSandbox
from tests.docker_support import requires_docker, run, with_sandbox

pytestmark = requires_docker


def test_workspace_is_a_committed_copy_of_the_repo() -> None:
    async def body(sb: DockerSandbox) -> None:
        entries = {e.name: e.kind for e in await sb.list_dir(".", 100)}
        assert entries["ranges.py"] == "file" and entries["tests"] == "dir" and entries[".git"] == "dir"
        status = await sb.exec((*HARNESS_GIT, "status", "--porcelain"), timeout_s=30)
        assert status.exit_code == 0 and status.stdout == ""
        patch, truncated = await final_patch(sb)
        assert patch == "" and not truncated
        assert sb.image_id is not None and sb.image_id.startswith("sha256:")

    run(with_sandbox(body))


def test_read_write_replace_and_patch() -> None:
    async def body(sb: DockerSandbox) -> None:
        text, truncated = await sb.read_text("ranges.py", 100_000)
        assert "range(lo, hi)" in text and not truncated
        w = await sb.replace_once("ranges.py", "range(lo, hi))", "range(lo, hi + 1))")
        assert w.old == text and "hi + 1" in w.new
        with pytest.raises(ValueError, match=r"not found|0"):
            await sb.replace_once("ranges.py", "no such text", "x")
        created = await sb.write_text("pkg/new_module.py", "X = 1\n")
        assert created.old is None
        head, truncated = await sb.read_text("ranges.py", 20)
        assert truncated and len(head) <= 20
        patch, _ = await final_patch(sb)
        assert "+            result.extend(range(lo, hi + 1))" in patch
        assert "pkg/new_module.py" in patch

    run(with_sandbox(body))


def test_line_endings_and_unicode_are_preserved() -> None:
    async def body(sb: DockerSandbox) -> None:
        await sb.write_text("crlf.txt", "a\r\nb\r\n")
        await sb.write_text("uni.txt", "naïve – ✓\n")
        assert (await sb.read_text("crlf.txt", 1000))[0] == "a\r\nb\r\n"
        await sb.replace_once("crlf.txt", "b", "c")
        assert (await sb.read_text("crlf.txt", 1000))[0] == "a\r\nc\r\n"
        assert (await sb.read_text("uni.txt", 1000))[0] == "naïve – ✓\n"

    run(with_sandbox(body))


@pytest.mark.parametrize("path", ["../etc/passwd", "/etc/passwd", "tests/../../etc/passwd", "link_out/passwd"])
def test_paths_cannot_escape_the_workspace(path: str) -> None:
    async def body(sb: DockerSandbox) -> None:
        # A symlink planted by agent code pointing outside the workspace must not be followed.
        await sb.exec(("ln", "-s", "/etc", "link_out"), timeout_s=10)
        with pytest.raises(SandboxPathError):
            await sb.resolve(path)
        with pytest.raises(SandboxPathError):
            await sb.read_text(path, 1000)
        with pytest.raises(SandboxPathError):
            await sb.write_text(path, "pwned")

    run(with_sandbox(body))


def test_writes_into_git_metadata_are_refused() -> None:
    async def body(sb: DockerSandbox) -> None:
        for path in (".git/hooks/pre-commit", ".git/config", "tests/../.git/HEAD"):
            with pytest.raises(SandboxPathError):
                await sb.write_text(path, "#!/bin/sh\necho pwned\n")

    run(with_sandbox(body))


def test_caches_are_excluded_from_the_patch() -> None:
    async def body(sb: DockerSandbox) -> None:
        res = await sb.exec(("python", "-m", "pytest", "-q", "tests"), timeout_s=60)
        assert res.exit_code == 1  # the toy bug is real
        await sb.exec(("python", "-c", "import ranges"), timeout_s=30)
        patch, _ = await final_patch(sb)
        assert "__pycache__" not in patch and ".pytest_cache" not in patch

    run(with_sandbox(body))
