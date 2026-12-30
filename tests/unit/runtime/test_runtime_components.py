"""Policy, redaction, budget, tool validation/parsing, repository digests, artifacts and sinks."""

from __future__ import annotations

import asyncio
import io
import tarfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from evoloop.contracts.enums import RunOutcome
from evoloop.contracts.events import TaskReceived
from evoloop.contracts.harness import CommandPolicy
from evoloop.contracts.model import Usage
from evoloop.runtime.budget import BudgetGuard
from evoloop.runtime.policy import check_command
from evoloop.runtime.redaction import REDACTED, Redactor
from evoloop.runtime.repos import LocalRepoResolver, RepositoryError, tar_tree, tree_digest
from evoloop.runtime.sandbox.base import FileWrite
from evoloop.runtime.tools import (
    ToolArgumentError,
    parse_pytest_summary,
    tool_schemas,
    truncate_for_model,
    unified_diff,
    validate_arguments,
)
from evoloop.trajectory.artifacts import ArtifactNotFoundError, InMemoryArtifactStore, LocalArtifactStore
from evoloop.trajectory.sinks import CollectingSink, SinkError
from tests.factories import v0_bundle
from tests.runtime_support import TOY, limits, toy_tasks

POLICY = CommandPolicy(allowed_executables=("python", "git", "ls"), deny_patterns=("pip install",))


# ---- command policy -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("argv", "rule"),
    [
        (["python", "-m", "pytest"], "ok"),
        ([], "empty_command"),
        (["/usr/bin/python", "x.py"], "path_executable"),
        (["..\\python"], "path_executable"),
        (["sh", "-c", "id"], "shell_or_wrapper"),
        (["env", "python"], "shell_or_wrapper"),
        (["curl", "http://example.com"], "not_allowlisted"),
        (["python", "-m", "pip install", "x"], "deny_pattern"),
        (["python", "a\x00b"], "invalid_argument"),
    ],
)
def test_command_policy(argv: list[str], rule: str) -> None:
    decision = check_command(argv, POLICY)
    assert decision.rule == rule
    assert decision.allowed == (rule == "ok")


# ---- redaction ----------------------------------------------------------------------------------------------------
def test_redactor_patterns_and_exact_secrets() -> None:
    r = Redactor(["my-very-secret-value", "short"])
    text = "key=my-very-secret-value sk-ABCDEFGHIJKLMNOPQRSTUV Bearer abcdefghijklmnopqrstu AKIAABCDEFGHIJKLMNOP short"
    out = r.text(text)
    assert "my-very-secret-value" not in out and "sk-ABC" not in out and "AKIA" not in out
    assert "short" in out  # below the minimum length: not treated as a secret (avoids mangling ordinary text)
    assert out.count(REDACTED) == 4


def test_redactor_from_environment_uses_secret_looking_names() -> None:
    r = Redactor.from_environment({"OPENAI_API_KEY": "abcdefgh12345", "PATH": "/usr/bin:/bin/x"})
    assert r.text("abcdefgh12345 /usr/bin:/bin/x") == f"{REDACTED} /usr/bin:/bin/x"


def test_redactor_event_roundtrip() -> None:
    r = Redactor(["supersecret123"])
    ev = TaskReceived(
        trajectory_id="t",
        seq=0,
        ts=datetime.now(UTC),
        task_id="x",
        agent_version_hash="sha256:" + "a" * 64,
        summary="leak supersecret123",
    )
    assert r.event(ev).summary == f"leak {REDACTED}"


# ---- budget -------------------------------------------------------------------------------------------------------
def test_budget_guard_limits() -> None:
    now = [0.0]
    b = BudgetGuard(
        limits(max_steps=2, max_tokens=100, max_usd=0.5, wall_seconds=10, command_timeout_seconds=8),
        monotonic=lambda: now[0],
    )
    assert b.exceeded() is None
    b.add_step()
    b.add_step()
    assert "step limit" in (b.exceeded() or "")
    b2 = BudgetGuard(limits(max_tokens=100), monotonic=lambda: now[0])
    b2.add_usage(Usage(prompt_tokens=90, completion_tokens=10), 0.0)
    assert "token limit" in (b2.exceeded() or "")
    b3 = BudgetGuard(limits(max_usd=0.5), monotonic=lambda: now[0])
    b3.add_usage(Usage(), 0.5)
    assert "cost limit" in (b3.exceeded() or "")
    b4 = BudgetGuard(limits(wall_seconds=10, command_timeout_seconds=8), monotonic=lambda: now[0])
    now[0] = 5.0
    assert b4.command_timeout() == 5.0
    now[0] = 10.0
    assert "wall-clock" in (b4.exceeded() or "") and b4.command_timeout() == 1.0


# ---- tools --------------------------------------------------------------------------------------------------------
def test_tool_schemas_require_rationale_and_respect_enabled() -> None:
    schemas = tool_schemas(("read_file", "finish"), {"read_file": "Read before editing."})
    assert [s.name for s in schemas] == ["read_file", "finish"]
    for s in schemas:
        assert "rationale" in s.parameters["required"]
        assert next(iter(s.parameters["properties"])) == "rationale"  # models write arguments in this order
        assert s.parameters["additionalProperties"] is False
    assert "Read before editing." in schemas[0].description


@pytest.mark.parametrize(
    ("name", "args", "error"),
    [
        ("nope", {"rationale": "r"}, "unknown tool"),
        ("read_file", None, "not valid JSON"),
        ("read_file", {"path": "a"}, "rationale"),
        ("read_file", {"path": "a", "rationale": "  "}, "rationale"),
        ("read_file", {"rationale": "r"}, "missing required"),
        ("read_file", {"path": 3, "rationale": "r"}, "type string"),
        ("read_file", {"path": "a", "start_line": True, "rationale": "r"}, "type integer"),
        ("read_file", {"path": "a", "extra": 1, "rationale": "r"}, "unexpected argument"),
        ("run_command", {"command": ["ls", 3], "rationale": "r"}, "list of strings"),
    ],
)
def test_validate_arguments_errors(name: str, args: dict[str, object] | None, error: str) -> None:
    with pytest.raises(ToolArgumentError, match=error):
        validate_arguments(name, args)  # type: ignore[arg-type]


def test_validate_arguments_ok() -> None:
    tool, args, rationale = validate_arguments("read_file", {"path": "a.py", "start_line": 2, "rationale": " why "})
    assert (tool, args, rationale) == ("read_file", {"path": "a.py", "start_line": 2}, "why")


@pytest.mark.parametrize(
    ("output", "code", "expected"),
    [
        ("3 passed in 0.1s", 0, (3, 0, 0)),
        ("1 failed, 2 passed, 1 skipped in 0.3s", 1, (2, 1, 0)),
        ("ERROR collecting tests/test_x.py\n1 error in 0.1s", 2, (0, 0, 1)),
        ("no tests ran in 0.01s", 5, (0, 0, 1)),
        ("Segmentation fault", 139, (0, 0, 1)),
        ("2 passed, 1 xfailed, 3 errors in 1s", 1, (2, 0, 3)),
    ],
)
def test_parse_pytest_summary(output: str, code: int, expected: tuple[int, int, int]) -> None:
    s = parse_pytest_summary(output, code)
    assert (s.passed, s.failed, s.errors) == expected


def test_truncate_and_diff() -> None:
    text = "a" * 10_000 + "TAIL"
    out = truncate_for_model(text, 1000)
    assert len(out) < 1100 and out.endswith("TAIL") and "omitted" in out
    diff, added, removed = unified_diff(FileWrite("x.py", "a\nb\n", "a\nc\nd\n"))
    assert (added, removed) == (2, 1) and diff.startswith("--- a/x.py")
    new_diff, added, removed = unified_diff(FileWrite("y.py", None, "z\n"))
    assert "--- /dev/null" in new_diff and (added, removed) == (1, 0)


# ---- repositories ------------------------------------------------------------------------------------------------
def test_tree_digest_matches_pinned_toy_tasks() -> None:
    for task in toy_tasks().values():
        assert tree_digest(TOY / "repos" / task.repository.name) == task.repository.commit


def test_tar_is_deterministic_and_normalised() -> None:
    root = TOY / "repos" / "ranges"
    assert tar_tree(root) == tar_tree(root)
    with tarfile.open(fileobj=io.BytesIO(tar_tree(root))) as tar:
        members = tar.getmembers()
    assert [m.name for m in members] == sorted(m.name for m in members)
    assert all(m.mtime == 0 and m.mode == 0o644 and m.uid == 0 for m in members)


def test_resolver_rejects_drift_and_unknown(tmp_path: Path) -> None:
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "a.py").write_text("x = 1\n")
    resolver = LocalRepoResolver({"r": tmp_path / "r"})
    ref = toy_tasks()["toy-ranges"].repository.model_copy(update={"name": "r", "commit": tree_digest(tmp_path / "r")})
    resolver.tar(ref)
    (tmp_path / "r" / "a.py").write_text("x = 2\n")
    with pytest.raises(RepositoryError, match="digest"):
        resolver.tar(ref)
    with pytest.raises(RepositoryError, match="unknown"):
        LocalRepoResolver({}).tar(ref)


# ---- artifacts and sinks --------------------------------------------------------------------------------------------
def test_artifact_stores(tmp_path: Path) -> None:
    for store in (InMemoryArtifactStore(), LocalArtifactStore(tmp_path)):
        ref = store.put(b"hello")
        assert ref == store.put(b"hello")
        assert store.get(ref) == b"hello"
        with pytest.raises(ArtifactNotFoundError):
            store.get("sha256:" + "0" * 64)
    local = LocalArtifactStore(tmp_path)
    ref = local.put(b"data")
    local._path(ref).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="corrupted"):
        local.get(ref)
    with pytest.raises(ValueError, match="invalid artifact ref"):
        local.get("sha256:../../etc")


def test_collecting_sink_enforces_order_and_finalisation() -> None:
    sink = CollectingSink()
    ev = TaskReceived(
        trajectory_id="t", seq=0, ts=datetime.now(UTC), task_id="x", agent_version_hash="sha256:" + "a" * 64
    )

    async def go() -> None:
        with pytest.raises(SinkError):
            await sink.finalize(RunOutcome.FINISHED)
        with pytest.raises(SinkError, match="expected seq 0"):
            await sink.emit(ev.model_copy(update={"seq": 1}))
        await sink.emit(ev)
        assert await sink.finalize(RunOutcome.FINISHED) == "t"
        with pytest.raises(SinkError, match="finalised"):
            await sink.emit(ev.model_copy(update={"seq": 1}))

    asyncio.run(go())


def test_v0_harness_still_valid_with_m1_contracts() -> None:
    assert v0_bundle().tools.enabled[-1] == "finish"
