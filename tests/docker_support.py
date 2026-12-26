"""Helpers for tests that need the real Docker sandbox. Such tests are marked ``docker`` and skip cleanly when the
engine or the sandbox image is unavailable (CI without Docker, a laptop with Docker Desktop stopped)."""

from __future__ import annotations

import asyncio
import functools
import shutil
import subprocess
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any

import pytest

from evoloop.contracts.sandbox import SandboxSpec
from evoloop.runtime.sandbox.docker import DockerSandbox, DockerSandboxFactory
from tests.runtime_support import toy_resolver, toy_tasks

LABEL_PREFIX = "pytest-"


@functools.cache
def docker_unavailable_reason() -> str | None:
    exe = shutil.which("docker")
    if exe is None:
        return "docker executable not found"
    try:
        info = subprocess.run([exe, "info", "--format", "{{.ServerVersion}}"], capture_output=True, timeout=30)
        if info.returncode != 0:
            return "docker engine not running"
        image = subprocess.run([exe, "image", "inspect", SandboxSpec().image], capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"docker not usable: {exc}"
    if image.returncode != 0:
        return f"sandbox image {SandboxSpec().image} not built (see sandbox/images/agent/Dockerfile)"
    return None


requires_docker = [
    pytest.mark.docker,
    pytest.mark.skipif(docker_unavailable_reason() is not None, reason=docker_unavailable_reason() or ""),
]


def run[T](coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def factory(**spec: Any) -> DockerSandboxFactory:
    return DockerSandboxFactory(SandboxSpec(**spec))


def toy_tar(name: str = "toy-ranges") -> bytes:
    return toy_resolver().tar(toy_tasks()[name].repository)


async def with_sandbox[T](body: Callable[[DockerSandbox], Awaitable[T]], *, repo: str = "toy-ranges", **spec: Any) -> T:
    sb = await factory(**spec).create(toy_tar(repo), f"{LABEL_PREFIX}{repo}")
    try:
        return await body(sb)
    finally:
        await sb.close()


def live_sandboxes() -> list[str]:
    """Container ids of sandboxes still running (any label); tests assert their own runs leave none behind."""
    out = subprocess.run(
        [shutil.which("docker") or "docker", "ps", "-q", "--filter", "label=org.evoloop.sandbox=1"],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    return out.stdout.split()
