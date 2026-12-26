"""M1 exit criterion: a scripted (fake-provider) agent solves the three toy tasks end-to-end in the real sandbox.

"Solved" is judged independently of the agent run: the extracted patch is applied to a fresh sandbox built from the
pristine repository and the task's hidden check is run there. The hidden check is also shown to fail on the
unpatched repository, so a passing result is evidence the patch did the work.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path

import pytest

from evoloop.contracts.enums import RunOutcome
from evoloop.contracts.model import ToolCallRequest
from evoloop.contracts.trajectory import Trajectory
from evoloop.runtime.loop import AgentLoop
from evoloop.runtime.memory_view import EmptyMemoryView
from evoloop.runtime.providers.fake import FakeProvider, FakeRule, FakeScript
from evoloop.runtime.providers.replay import RecordingProvider, ReplayProvider
from evoloop.runtime.redaction import Redactor
from evoloop.runtime.sandbox.base import HARNESS_GIT
from evoloop.trajectory.artifacts import InMemoryArtifactStore
from evoloop.trajectory.sinks import CollectingSink, assemble_trajectory
from tests.docker_support import factory, requires_docker, toy_tar
from tests.factories import coder_model
from tests.fakes import call, text_reply, tool_reply
from tests.runtime_support import TOY, harness, header, limits, toy_resolver, toy_tasks

pytestmark = requires_docker

FIXES: dict[str, ToolCallRequest] = {
    "toy-ranges": call("apply_edit", path="ranges.py", old_text="range(lo, hi))", new_text="range(lo, hi + 1))"),
    "toy-textstats": call(
        "apply_edit",
        path="textstats.py",
        old_text="    return len(text.split())\n",
        new_text=(
            "    return len(text.split())\n\n\n"
            "def word_frequencies(text: str) -> dict[str, int]:\n"
            '    """Case-insensitive counts of whitespace-separated words."""\n'
            "    counts: dict[str, int] = {}\n"
            "    for word in text.lower().split():\n"
            "        counts[word] = counts.get(word, 0) + 1\n"
            "    return counts\n"
        ),
    ),
    "toy-inventory": call(
        "apply_edit", path="inventory.py", old_text="raise KeyError(name)", new_text="raise OutOfStockError(name)"
    ),
}
SOURCE = {"toy-ranges": "ranges.py", "toy-textstats": "textstats.py", "toy-inventory": "inventory.py"}


def script(task_id: str) -> list[FakeRule]:
    return [
        text_reply("1. Read the module\n2. Reproduce with the visible tests\n3. Fix\n4. Re-run the tests"),
        tool_reply(call("read_file", path=SOURCE[task_id])),
        tool_reply(call("run_tests", call_id="t-before")),
        tool_reply(FIXES[task_id]),
        tool_reply(call("run_tests", call_id="t-after")),
        tool_reply(call("finish", summary="Fixed and verified with the visible tests.")),
    ]


async def run_agent(task_id: str, provider: object) -> tuple[Trajectory, str]:
    task = toy_tasks()[task_id]
    store = InMemoryArtifactStore()
    loop = AgentLoop(provider, coder_model(), factory(), toy_resolver(), store, Redactor(()))  # type: ignore[arg-type]
    sink = CollectingSink()
    result, info = await loop.run_detailed(task, harness(), EmptyMemoryView(), limits(), sink, seed=5)
    traj = assemble_trajectory(
        header(task, harness(), limits(), seed=5),
        sink.events,
        result,
        started_at=info.started_at,
        ended_at=info.ended_at or datetime.now(UTC),
        sandbox_image_id=info.sandbox_image_id,
        sandbox_ms=info.sandbox_ms,
    )
    assert result.final_patch_ref is not None
    return traj, store.get(result.final_patch_ref).decode("utf-8")


async def hidden_check(task_id: str, patch: str | None) -> int:
    """Exit code of the hidden check in a fresh sandbox, after applying ``patch`` (None = unpatched)."""
    check = (TOY / "checks" / f"{task_id.removeprefix('toy-')}_check.py").read_text(encoding="utf-8")
    sb = await factory().create(toy_tar(task_id), f"pytest-hidden-{task_id}")
    try:
        if patch is not None:
            applied = await sb.exec((*HARNESS_GIT, "apply", "--index", "-"), timeout_s=30, stdin=patch.encode())
            assert applied.exit_code == 0, applied.stderr
        await sb.write_text("hidden_check.py", check)
        res = await sb.exec(("python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "hidden_check.py"), timeout_s=60)
        return res.exit_code
    finally:
        await sb.close()


@pytest.mark.parametrize("task_id", sorted(FIXES))
def test_scripted_agent_solves_toy_task(task_id: str) -> None:
    provider = FakeProvider(FakeScript(rules=tuple(script(task_id))), coder_model())
    traj, patch = asyncio.run(run_agent(task_id, provider))

    assert traj.outcome is RunOutcome.FINISHED
    assert traj.sandbox_image_id is not None and traj.sandbox_image_id.startswith("sha256:")
    results = [e for e in traj.events if e.type == "test_result"]
    assert len(results) == 2
    assert results[0].failed + results[0].errors > 0, "visible tests must fail before the fix"
    assert traj.visible_tests is not None and traj.visible_tests.all_passed
    assert patch.startswith("diff --git")

    assert asyncio.run(hidden_check(task_id, None)) != 0, "hidden check must fail on the unpatched repo"
    assert asyncio.run(hidden_check(task_id, patch)) == 0


def test_record_and_replay_reproduce_the_run(tmp_path: Path) -> None:
    task_id = "toy-ranges"
    recording = tmp_path / "toy-ranges.jsonl"
    live = RecordingProvider(FakeProvider(FakeScript(rules=tuple(script(task_id))), coder_model()), recording)
    first, patch1 = asyncio.run(run_agent(task_id, live))
    replay = ReplayProvider(recording, mode="sequential")
    second, patch2 = asyncio.run(run_agent(task_id, replay))

    assert replay.remaining == 0
    # Divergent request hashes come only from nondeterministic tool output (pytest timings), never from the
    # model side: the first request (task statement + harness) is byte-identical.
    assert 0 not in replay.divergences
    assert patch1 == patch2
    assert first.outcome is second.outcome is RunOutcome.FINISHED

    def shape(t: Trajectory) -> list[tuple[str, ...]]:
        out: list[tuple[str, ...]] = []
        for e in t.events:
            if e.type == "tool_invoked":
                out.append((e.type, e.tool, e.arguments_preview))
            elif e.type == "test_result":
                out.append((e.type, str(e.passed), str(e.failed)))
            else:
                out.append((e.type,))
        return out

    assert shape(first) == shape(second)
    assert first.usage == second.usage
