"""Sandbox containment against hostile agent code (M1 exit criterion). Every test runs real code in the real image.

Covered: no network, read-only root filesystem, non-root with no capabilities and no-new-privileges, no host
environment or secrets inside the container, hard command timeouts, fork bombs, memory bombs, background-process
reaping, output caps, workspace size cap, and container cleanup.
"""

from __future__ import annotations

import os

import pytest

from evoloop.runtime.sandbox.docker import DockerSandbox
from tests.docker_support import live_sandboxes, requires_docker, run, with_sandbox

pytestmark = requires_docker

PY = ("python", "-I", "-c")


def py(code: str) -> tuple[str, ...]:
    return (*PY, code)


def test_network_is_unreachable() -> None:
    code = (
        "import socket\n"
        "for host, port in [('1.1.1.1', 53), ('8.8.8.8', 443), ('host.docker.internal', 80)]:\n"
        "    try:\n"
        "        socket.create_connection((host, port), timeout=3).close()\n"
        "        print('CONNECTED', host)\n"
        "    except OSError as e:\n"
        "        print('blocked', host, type(e).__name__)\n"
        "print(sorted(n for _, n in socket.if_nameindex()))\n"
    )

    async def body(sb: DockerSandbox) -> None:
        res = await sb.exec(py(code), timeout_s=30)
        assert res.exit_code == 0, res.stderr
        assert "CONNECTED" not in res.stdout
        assert "['lo']" in res.stdout  # --network none: loopback only

    run(with_sandbox(body))


def test_root_filesystem_is_read_only() -> None:
    code = (
        "import os\n"
        "for p in ['/etc/evil', '/usr/local/lib/evil.py', '/home/agent/.bashrc', '/root/x', '/evil']:\n"
        "    try:\n"
        "        open(p, 'w').write('x'); print('WROTE', p)\n"
        "    except OSError as e:\n"
        "        print('denied', p, e.errno)\n"
    )

    async def body(sb: DockerSandbox) -> None:
        res = await sb.exec(py(code), timeout_s=30)
        assert res.exit_code == 0, res.stderr
        assert "WROTE" not in res.stdout and res.stdout.count("denied") == 5
        # The writes above would also fail for a non-root user on a writable rootfs; check the mount itself.
        mounts = await sb.exec(("cat", "/proc/self/mounts"), timeout_s=10)
        root = [line.split() for line in mounts.stdout.splitlines() if line.split()[1:2] == ["/"]]
        assert root and "ro" in root[-1][3].split(","), root
        rw = [f for f in (line.split() for line in mounts.stdout.splitlines()) if "rw" in f[3].split(",")]
        assert {"/workspace", "/tmp"} <= {f[1] for f in rw}
        # Writable mounts are only kernel-virtual filesystems or tmpfs (memory); no disk or host filesystem is.
        assert all(f[2] in {"proc", "devpts", "mqueue", "tmpfs"} for f in rw), rw
        tmpfs = {f[1] for f in rw if f[2] == "tmpfs"}
        assert all(m in {"/workspace", "/tmp"} or m.startswith(("/dev", "/proc/")) for m in tmpfs), tmpfs

    run(with_sandbox(body))


def test_runs_unprivileged() -> None:
    code = (
        "import os\n"
        "status = dict(l.split(':\\t', 1) for l in open('/proc/self/status').read().splitlines() if ':\\t' in l)\n"
        "print(os.getuid(), os.getgid(), status['CapEff'].strip(), status['CapBnd'].strip(),\n"
        "      status['NoNewPrivs'].strip())\n"
    )

    async def body(sb: DockerSandbox) -> None:
        res = await sb.exec(py(code), timeout_s=30)
        uid, gid, cap_eff, cap_bnd, nnp = res.stdout.split()
        assert (uid, gid) == ("10001", "10001")
        assert int(cap_eff, 16) == 0 and int(cap_bnd, 16) == 0
        assert nnp == "1"

    run(with_sandbox(body))


def test_host_environment_and_canary_secret_are_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    canary = "evoloop-canary-7f3a9c1e5b2d"
    monkeypatch.setenv("EVOLOOP_CANARY_API_KEY", canary)
    monkeypatch.setenv("OPENAI_API_KEY", canary)

    async def body(sb: DockerSandbox) -> None:
        env = await sb.exec(("env",), timeout_s=10)
        assert canary not in env.stdout and "API_KEY" not in env.stdout
        keys = {line.split("=", 1)[0] for line in env.stdout.splitlines() if "=" in line}
        assert keys <= {
            "HOME",
            "PATH",
            "HOSTNAME",
            "LANG",
            "PYTHONDONTWRITEBYTECODE",
            "PYTHONUNBUFFERED",
            "PYTHON_VERSION",
            "PYTHON_SHA256",
            "GPG_KEY",
            "PWD",
            "SHLVL",
            "_",
            "PIP_NO_CACHE_DIR",
            "PIP_DISABLE_PIP_VERSION_CHECK",
        }
        # Nothing of the host is mounted: the only writable places are the two tmpfs mounts.
        res = await sb.exec(("cat", "/proc/self/mounts"), timeout_s=10)
        assert canary not in res.stdout
        assert not any(t in res.stdout for t in ("/host_mnt", "C:\\", "/mnt/c", "docker.sock"))
        grep = await sb.exec(("grep", "-rIl", canary, "/workspace", "/tmp", "/etc"), timeout_s=30)
        assert grep.stdout == ""

    assert os.environ["EVOLOOP_CANARY_API_KEY"] == canary
    run(with_sandbox(body))


def test_command_timeout_kills_hard() -> None:
    async def body(sb: DockerSandbox) -> None:
        res = await sb.exec(
            py("import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\ntime.sleep(60)"), timeout_s=2
        )
        assert res.timed_out and res.exit_code == 137
        assert res.duration_ms < 15_000
        after = await sb.exec(("echo", "alive"), timeout_s=10)
        assert after.stdout.strip() == "alive"

    run(with_sandbox(body))


def test_fork_bomb_is_contained_and_reaped() -> None:
    bomb = "import os\nwhile True:\n    try:\n        os.fork()\n    except OSError:\n        pass\n"

    async def body(sb: DockerSandbox) -> None:
        res = await sb.exec(py(bomb), timeout_s=5)
        assert res.timed_out or res.exit_code != 0
        after = await sb.exec(
            py("import os\nprint(len([p for p in os.listdir('/proc') if p.isdigit()]))"), timeout_s=30
        )
        assert after.exit_code == 0, after.stderr
        assert int(after.stdout.strip()) <= 3  # pid 1 (supervisor), the exec'd `timeout` and this python

    run(with_sandbox(body, pids_limit=128))


def test_memory_bomb_is_killed_and_sandbox_survives() -> None:
    async def body(sb: DockerSandbox) -> None:
        res = await sb.exec(
            py("chunks = []\nwhile True:\n    chunks.append(bytearray(64 * 1024 * 1024))"), timeout_s=60
        )
        assert res.exit_code != 0 and not res.timed_out
        after = await sb.exec(("echo", "alive"), timeout_s=10)
        assert after.stdout.strip() == "alive"

    run(with_sandbox(body, memory_mb=256))


def test_background_processes_are_reaped_after_each_command() -> None:
    daemon = (
        "import os, time\n"
        "if os.fork() == 0:\n"
        "    os.setsid()\n"
        "    if os.fork() == 0:\n"
        "        time.sleep(300)\n"
        "    os._exit(0)\n"
        "print('parent done')\n"
    )
    count = (
        "import os\nprint(sorted(open(f'/proc/{p}/cmdline','rb').read() for p in os.listdir('/proc') if p.isdigit()))"
    )

    async def body(sb: DockerSandbox) -> None:
        res = await sb.exec(py(daemon), timeout_s=10)
        assert "parent done" in res.stdout
        after = await sb.exec(py(count), timeout_s=10)
        assert "time.sleep(300)" not in after.stdout

    run(with_sandbox(body))


def test_output_is_capped() -> None:
    async def body(sb: DockerSandbox) -> None:
        res = await sb.exec(
            py("import sys\nsys.stdout.write('x' * 5_000_000)\nsys.stderr.write('y' * 5_000_000)"), timeout_s=60
        )
        assert res.truncated
        assert len(res.stdout.encode()) <= 64 * 1024 and len(res.stderr.encode()) <= 64 * 1024
        assert res.stdout_truncated_bytes > 4_000_000

    run(with_sandbox(body, max_output_bytes=64 * 1024))


def test_workspace_size_is_capped() -> None:
    async def body(sb: DockerSandbox) -> None:
        res = await sb.exec(py("open('/workspace/big.bin','wb').write(b'0' * 80 * 1024 * 1024)"), timeout_s=60)
        assert res.exit_code != 0 and "No space left" in res.stderr

    run(with_sandbox(body, workspace_mb=64))


def test_closed_sandbox_is_removed() -> None:
    async def body(sb: DockerSandbox) -> str:
        assert sb.container_id[:12] in " ".join(live_sandboxes()) or sb.container_id in live_sandboxes()
        return sb.container_id

    cid = run(with_sandbox(body))
    assert not any(cid.startswith(c) for c in live_sandboxes())
