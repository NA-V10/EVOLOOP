"""Hardened Docker sandbox (architecture.md section 6).

Container: ``--network none``, read-only rootfs, tmpfs ``/tmp`` and ``/workspace`` (no host volumes or bind mounts),
``--cap-drop ALL``, ``no-new-privileges``, non-root uid, pids/memory/cpu limits, and an explicit minimal environment
(nothing from the host environment, so secrets cannot leak in). Every command runs under in-container
``timeout -s KILL`` plus a host-side deadline, and stray processes are reaped after each command so nothing
outlives the command that started it.

Reaping is done by PID 1 itself (``SUPERVISOR``), not by a new ``docker exec``: after a fork bomb the pid table is
full and no new process can start, so an exec-based reaper silently fails and the sandbox stays wedged. The host
sends ``SIGUSR1`` with ``docker kill`` (which needs no process inside the container); PID 1 then SIGKILLs every
other process and reaps the zombies, and the host waits, with ``docker top``, until PID 1 is alone. PID 1 also
reaps orphaned zombies continuously, which ``sleep infinity`` never did, so dead processes cannot leak pids.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import time
from collections.abc import Sequence
from typing import Any

from evoloop.contracts.sandbox import SandboxSpec
from evoloop.runtime.sandbox.base import (
    HARNESS_GIT,
    WORKSPACE,
    DirEntry,
    ExecResult,
    FileWrite,
    SandboxError,
    SandboxPathError,
)
from evoloop.runtime.sandbox.fs_helper import FS_HELPER

HOST_GRACE_S = 10.0
SANDBOX_ENV = {
    "HOME": "/tmp",  # noqa: S108 - container path (tmpfs), not the host
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONUNBUFFERED": "1",
    "LANG": "C.UTF-8",
}
# Never let caches show up in the final patch.
GIT_EXCLUDES = "__pycache__/\n*.pyc\n.pytest_cache/\n.mypy_cache/\n.ruff_cache/\n"
REAP_DEADLINE_S = 20.0
SUPERVISOR = """\
import os, signal, time

ME = os.getpid()


def collect():
    try:
        while os.waitpid(-1, os.WNOHANG)[0] > 0:
            pass
    except ChildProcessError:
        pass


def reap(*_):
    for _ in range(2000):
        try:
            os.kill(-1, signal.SIGKILL)
        except ProcessLookupError:
            pass
        collect()
        if not [p for p in os.listdir("/proc") if p.isdigit() and int(p) != ME]:
            return
        time.sleep(0.005)


signal.signal(signal.SIGUSR1, reap)
signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
while True:
    collect()
    time.sleep(0.2)
"""


async def _read_capped(stream: asyncio.StreamReader | None, cap: int) -> tuple[bytes, int]:
    if stream is None:
        return b"", 0
    kept = bytearray()
    dropped = 0
    while chunk := await stream.read(65536):
        room = cap - len(kept)
        if room > 0:
            kept += chunk[:room]
        dropped += max(0, len(chunk) - max(room, 0))
    return bytes(kept), dropped


class DockerSandbox:
    def __init__(self, container_id: str, spec: SandboxSpec, docker: str, image_id: str | None) -> None:
        self._cid = container_id
        self._spec = spec
        self._docker = docker
        self._image_id = image_id
        self._closed = False

    @property
    def container_id(self) -> str:
        return self._cid

    @property
    def image_id(self) -> str | None:
        return self._image_id

    async def _raw_exec(self, argv: Sequence[str], *, timeout_s: float, stdin: bytes | None, cwd: str) -> ExecResult:
        if self._closed:
            raise SandboxError("sandbox is closed")
        if any("\x00" in a for a in argv):
            raise SandboxPathError("NUL byte in argument")
        seconds = max(1, int(timeout_s + 0.999))
        cmd = [
            self._docker,
            "exec",
            *(["-i"] if stdin is not None else []),
            "-w",
            cwd,
            self._cid,
            "timeout",
            "-s",
            "KILL",
            str(seconds),
            *argv,
        ]
        start = time.monotonic()
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as exc:
            raise SandboxError(f"cannot run docker: {exc}") from exc
        cap = self._spec.max_output_bytes

        async def drive() -> tuple[tuple[bytes, int], tuple[bytes, int]]:
            if stdin is not None and proc.stdin is not None:
                proc.stdin.write(stdin)
                with contextlib.suppress(ConnectionError):
                    await proc.stdin.drain()
                proc.stdin.close()
            out, err = await asyncio.gather(_read_capped(proc.stdout, cap), _read_capped(proc.stderr, cap))
            await proc.wait()
            return out, err

        try:
            (out, out_drop), (err, err_drop) = await asyncio.wait_for(drive(), timeout=seconds + HOST_GRACE_S)
        except TimeoutError as exc:
            proc.kill()
            await self.close()
            raise SandboxError(f"host-side deadline exceeded for {argv[:1]}; sandbox killed") from exc
        duration = (time.monotonic() - start) * 1000
        code = proc.returncode if proc.returncode is not None else -1
        # `timeout -s KILL` exits 137 when it kills the command; OOM kills also give 137, distinguished by time.
        timed_out = code == 137 and duration >= seconds * 1000 - 250
        return ExecResult(
            code,
            out.decode("utf-8", "replace"),
            err.decode("utf-8", "replace"),
            duration,
            timed_out,
            out_drop,
            err_drop,
        )

    async def exec(
        self, argv: Sequence[str], *, timeout_s: float, stdin: bytes | None = None, cwd: str = WORKSPACE
    ) -> ExecResult:
        try:
            return await self._raw_exec(argv, timeout_s=timeout_s, stdin=stdin, cwd=cwd)
        finally:
            if not self._closed:
                await self._reap()

    async def _docker_cmd(self, *args: str) -> tuple[int, str, str]:
        proc = await asyncio.create_subprocess_exec(
            self._docker, *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=30)
        except TimeoutError as exc:
            proc.kill()
            raise SandboxError(f"docker {args[0]} timed out") from exc
        return proc.returncode or 0, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")

    async def _reap(self) -> None:
        """Kill everything but PID 1 (daemons, background loops, fork-bomb survivors) and wait until it is done.

        If the sandbox cannot be brought back to a single process it is destroyed: a sandbox in an unknown state
        must not run the next command.
        """
        try:
            code, _, err = await self._docker_cmd("kill", "--signal", "USR1", self._cid)
            if code != 0:
                raise SandboxError(f"cannot signal sandbox supervisor: {err.strip()[:300]}")
            deadline = time.monotonic() + REAP_DEADLINE_S
            while True:
                code, out, err = await self._docker_cmd("top", self._cid)
                if code != 0:
                    raise SandboxError(f"cannot list sandbox processes: {err.strip()[:300]}")
                if len([line for line in out.splitlines()[1:] if line.strip()]) <= 1:
                    return
                if time.monotonic() > deadline:
                    raise SandboxError("stray processes could not be reaped")
                await asyncio.sleep(0.05)
        except SandboxError:
            await self.close()
            raise

    async def _fs(self, op: str, request: dict[str, Any]) -> dict[str, Any]:
        res = await self._raw_exec(
            ("python", "-I", "-c", FS_HELPER, op), timeout_s=30, stdin=json.dumps(request).encode(), cwd=WORKSPACE
        )
        try:
            payload: dict[str, Any] = json.loads(res.stdout)
        except json.JSONDecodeError as exc:
            raise SandboxError(f"fs helper failed (exit {res.exit_code}): {res.stderr[-500:]}") from exc
        if not payload.get("ok"):
            kind, msg = payload.get("kind"), str(payload.get("error"))
            if kind == "path":
                raise SandboxPathError(msg)
            raise ValueError(msg)
        return payload

    async def resolve(self, path: str) -> str:
        return str((await self._fs("resolve", {"path": path}))["path"])

    async def read_text(self, path: str, max_bytes: int) -> tuple[str, bool]:
        p = await self._fs("read", {"path": path, "max_bytes": max_bytes})
        return str(p["content"]), bool(p["truncated"])

    async def write_text(self, path: str, content: str) -> FileWrite:
        p = await self._fs("write", {"path": path, "content": content})
        return FileWrite(path=p["path"], old=p["old"], new=p["new"])

    async def replace_once(self, path: str, old: str, new: str) -> FileWrite:
        p = await self._fs("replace", {"path": path, "old": old, "new": new})
        return FileWrite(path=p["path"], old=p["old"], new=p["new"])

    async def list_dir(self, path: str, limit: int) -> list[DirEntry]:
        p = await self._fs("list", {"path": path, "limit": limit})
        return [DirEntry(name=e["name"], kind=e["kind"], size=int(e["size"])) for e in p["entries"]]

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        proc = await asyncio.create_subprocess_exec(
            self._docker,
            "rm",
            "-f",
            self._cid,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await proc.wait()


class DockerSandboxFactory:
    def __init__(self, spec: SandboxSpec, docker: str | None = None) -> None:
        exe = docker or shutil.which("docker")
        if exe is None:
            raise SandboxError("docker executable not found")
        self._docker = exe
        self.spec = spec
        self._image_id: str | None = None

    async def _run(self, *args: str, stdin: bytes | None = None, timeout: float = 120) -> tuple[int, str, str]:
        proc = await asyncio.create_subprocess_exec(
            self._docker,
            *args,
            stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate(stdin), timeout=timeout)
        except TimeoutError as exc:
            proc.kill()
            raise SandboxError(f"docker {args[0]} timed out") from exc
        return proc.returncode or 0, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")

    async def image_id(self) -> str:
        if self._image_id is None:
            code, out, err = await self._run("image", "inspect", "--format", "{{.Id}}", self.spec.image)
            if code != 0:
                raise SandboxError(f"sandbox image {self.spec.image!r} not available: {err.strip()}")
            self._image_id = out.strip()
        return self._image_id

    def run_args(self, label: str) -> list[str]:
        s = self.spec
        args = [
            "run",
            "-d",
            "--rm",
            "--network",
            s.network,
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--pids-limit",
            str(s.pids_limit),
            "--memory",
            f"{s.memory_mb}m",
            "--memory-swap",
            f"{s.memory_mb}m",
            "--cpus",
            str(s.cpus),
            "--user",
            f"{s.uid}:{s.uid}",
            "--tmpfs",
            f"/tmp:rw,nosuid,nodev,size={s.tmp_mb}m",  # noqa: S108 - container tmpfs
            "--tmpfs",
            f"{WORKSPACE}:rw,nosuid,nodev,size={s.workspace_mb}m,uid={s.uid},gid={s.uid},mode=0755",
            "--label",
            "org.evoloop.sandbox=1",
            "--label",
            f"org.evoloop.run={label}",
            "--workdir",
            WORKSPACE,
        ]
        for key, value in SANDBOX_ENV.items():
            args += ["--env", f"{key}={value}"]
        return [*args, s.image, "python", "-I", "-c", SUPERVISOR]

    async def create(self, repo_tar: bytes, label: str) -> DockerSandbox:
        image_id = await self.image_id()
        code, out, err = await self._run(*self.run_args(label))
        if code != 0:
            raise SandboxError(f"docker run failed: {err.strip()}")
        sandbox = DockerSandbox(out.strip(), self.spec, self._docker, image_id)
        try:
            steps: list[tuple[Sequence[str], bytes | None]] = [
                (("tar", "-xf", "-", "-C", WORKSPACE, "--no-same-owner"), repo_tar),
                ((*HARNESS_GIT, "init", "-q"), None),
                (("python", "-I", "-c", f"open('.git/info/exclude','a').write({GIT_EXCLUDES!r})"), None),
                ((*HARNESS_GIT, "add", "-A"), None),
                ((*HARNESS_GIT, "commit", "-q", "--no-gpg-sign", "--allow-empty", "-m", "evoloop base"), None),
            ]
            for argv, data in steps:
                res = await sandbox._raw_exec(argv, timeout_s=60, stdin=data, cwd=WORKSPACE)
                if res.exit_code != 0:
                    raise SandboxError(f"workspace setup failed at {argv[0]}: {res.stderr.strip()[:500]}")
        except BaseException:
            await sandbox.close()
            raise
        return sandbox
