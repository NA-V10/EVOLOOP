"""Agent loop behaviour against an in-memory sandbox (no Docker): termination modes, gating, reflection, policy,
budgets, redaction and event integrity."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

from evoloop.contracts.enums import MemoryType, RunOutcome
from evoloop.contracts.events import TRAJECTORY_EVENT_ADAPTER
from evoloop.contracts.memory import RetrievalQuery, RetrievalResult, RetrievedItem
from evoloop.contracts.trajectory import RunResult
from evoloop.runtime.memory_view import EmptyMemoryView
from evoloop.trajectory.sinks import CollectingSink, assemble_trajectory
from tests.fakes import FAIL, PASS, FakeSandboxFactory, call, text_reply, tool_reply
from tests.runtime_support import harness, header, limits, make_loop, toy_tasks

TASK = toy_tasks()["toy-ranges"]
PLAN = text_reply("1. Read ranges.py\n2. Fix the inclusive bound\n3. Run the tests")
FIX = call("apply_edit", path="ranges.py", old_text="range(lo, hi))", new_text="range(lo, hi + 1))")


def run(
    rules: list[Any],
    *,
    h: Any = None,
    lim: Any = None,
    factory: FakeSandboxFactory | None = None,
    memory: Any = None,
    secrets: tuple[str, ...] = (),
) -> tuple[RunResult, CollectingSink, Any, Any]:
    factory = factory or FakeSandboxFactory(TASK.visible_test_command)
    loop, provider, store = make_loop(rules, factory, secrets=secrets)
    sink = CollectingSink()
    result = asyncio.run(loop.run(TASK, h or harness(), memory or EmptyMemoryView(), lim or limits(), sink, seed=7))
    return result, sink, provider, store


def types(sink: CollectingSink) -> list[str]:
    return [e.type for e in sink.events]


def test_happy_path_events_patch_and_trajectory() -> None:
    factory = FakeSandboxFactory(TASK.visible_test_command)
    factory.test_results = [FAIL, PASS]
    rules = [
        PLAN,
        tool_reply(call("read_file", path="ranges.py")),
        tool_reply(call("run_tests", call_id="t1")),
        tool_reply(FIX),
        tool_reply(call("run_tests", call_id="t2")),
        tool_reply(call("finish", summary="Fixed.")),
    ]
    result, sink, provider, store = run(rules, factory=factory)
    assert result.outcome is RunOutcome.FINISHED
    t = types(sink)
    assert t[0] == "task_received" and t[-1] == "task_completed"
    assert "plan_created" in t and "file_modified" in t and t.count("test_result") == 2
    assert result.final_patch_ref is not None
    assert "hi + 1" in store.get(result.final_patch_ref).decode()
    assert factory.created[0].closed
    traj = assemble_trajectory(
        header(TASK, harness(), limits()),
        sink.events,
        result,
        started_at=datetime.now(UTC),
        ended_at=datetime.now(UTC),
        sandbox_image_id="sha256:" + "0" * 64,
        sandbox_ms=1.0,
    )
    assert traj.visible_tests is not None and traj.visible_tests.all_passed
    assert traj.usage.total_tokens == result.usage.total_tokens > 0
    assert all(r.seed == 7 for r in provider.calls)


def test_events_are_contiguous_and_valid() -> None:
    _, sink, _, _ = run([PLAN, tool_reply(call("run_tests")), tool_reply(call("finish", summary="x"))])
    assert [e.seq for e in sink.events] == list(range(len(sink.events)))
    for e in sink.events:
        assert TRAJECTORY_EVENT_ADAPTER.validate_json(TRAJECTORY_EVENT_ADAPTER.dump_json(e)) == e


def test_finish_is_gated_until_tests_run_after_an_edit() -> None:
    rules = [
        PLAN,
        tool_reply(FIX),
        tool_reply(call("finish", call_id="f1", summary="done")),
        tool_reply(call("run_tests")),
        tool_reply(call("finish", call_id="f2", summary="done")),
    ]
    result, sink, _, _ = run(rules)
    assert result.outcome is RunOutcome.FINISHED
    assert any(e.type == "tool_response" and "declined" in e.summary for e in sink.events)


def test_no_verify_gate_when_disabled() -> None:
    rules = [PLAN, tool_reply(FIX), tool_reply(call("finish", summary="done"))]
    result, sink, _, _ = run(rules, h=harness(verify_before_finish=False))
    assert result.outcome is RunOutcome.FINISHED
    assert "test_executed" not in types(sink)


def test_reflection_on_failing_tests_when_enabled() -> None:
    factory = FakeSandboxFactory(TASK.visible_test_command)
    factory.test_results = [FAIL, PASS]
    rules = [
        PLAN,
        tool_reply(call("run_tests", call_id="t1")),
        tool_reply(call("finish", call_id="f1", summary="x")),
        text_reply("I never changed the bound; I will edit the range call."),
        tool_reply(FIX),
        tool_reply(call("run_tests", call_id="t2")),
        tool_reply(call("finish", call_id="f2", summary="Fixed.")),
    ]
    result, sink, _, _ = run(rules, h=harness(reflect_on_failure=True, max_reflections=1), factory=factory)
    assert result.outcome is RunOutcome.FINISHED
    rec = [e for e in sink.events if e.type == "recovery_attempted"]
    assert len(rec) == 1 and "bound" in rec[0].strategy


def test_without_reflection_finish_with_failing_tests_is_accepted() -> None:
    factory = FakeSandboxFactory(TASK.visible_test_command)
    factory.test_results = [FAIL]
    result, sink, _, _ = run(
        [PLAN, tool_reply(call("run_tests")), tool_reply(call("finish", summary="x"))], factory=factory
    )
    assert result.outcome is RunOutcome.FINISHED  # the grader, not the runtime, decides pass/fail
    assert "recovery_attempted" not in types(sink)


def test_repeated_replies_without_tools_end_as_agent_error() -> None:
    result, _, _, _ = run([PLAN, text_reply("hmm"), text_reply("hmm"), text_reply("hmm")])
    assert result.outcome is RunOutcome.AGENT_ERROR


def test_invalid_calls_end_as_agent_error() -> None:
    bad = [tool_reply(call("read_file", call_id=f"b{i}", rationale=None, path="ranges.py")) for i in range(5)]
    result, sink, _, _ = run([PLAN, *bad])
    assert result.outcome is RunOutcome.AGENT_ERROR
    assert sum(1 for e in sink.events if e.type == "error_encountered" and "rationale" in e.message) == 5


def test_unknown_and_disabled_tools_are_rejected() -> None:
    rules = [
        PLAN,
        tool_reply(call("exec_python", code="1")),
        tool_reply(call("invoke_skill", skill_id="s")),
        tool_reply(call("finish", summary="x")),
    ]
    result, sink, _, _ = run(rules)
    assert result.outcome is RunOutcome.FINISHED
    msgs = [e.message for e in sink.events if e.type == "error_encountered"]
    assert any("unknown tool" in m for m in msgs) and any("not enabled" in m for m in msgs)


def test_policy_violations_trigger_safety_stop() -> None:
    rules = [
        PLAN,
        tool_reply(call("run_command", call_id="p1", command=["curl", "http://x"])),
        tool_reply(call("read_file", call_id="p2", path="../../etc/passwd")),
        tool_reply(call("run_command", call_id="p3", command=["/bin/sh", "-c", "id"])),
    ]
    result, sink, _, _ = run(rules)
    assert result.outcome is RunOutcome.SAFETY_STOP
    rules_hit = [e.rule for e in sink.events if e.type == "policy_violation"]
    assert rules_hit == ["not_allowlisted", "path_escape", "path_executable"]


def test_step_budget_ends_run() -> None:
    rules = [PLAN, *[tool_reply(call("list_dir", call_id=f"l{i}", path=".")) for i in range(10)]]
    result, sink, _, _ = run(rules, lim=limits(max_steps=4))
    assert result.outcome is RunOutcome.BUDGET_EXCEEDED
    assert sum(1 for e in sink.events if e.type == "tool_invoked") == 4


def test_token_budget_ends_run() -> None:
    result, sink, _, _ = run([PLAN, tool_reply(call("list_dir", path="."))], lim=limits(max_tokens=20))
    assert result.outcome is RunOutcome.BUDGET_EXCEEDED
    assert any(e.type == "error_encountered" and "token limit" in e.message for e in sink.events)


def test_provider_failure_is_env_error() -> None:
    result, sink, _, _ = run([PLAN])  # script exhausted on the second call
    assert result.outcome is RunOutcome.ENV_ERROR
    assert any(e.type == "error_encountered" and e.source == "provider" for e in sink.events)


def test_repository_digest_mismatch_is_env_error() -> None:
    bad = TASK.model_copy(update={"repository": TASK.repository.model_copy(update={"commit": "0" * 40})})
    factory = FakeSandboxFactory(TASK.visible_test_command)
    loop, _, _ = make_loop([PLAN], factory)
    sink = CollectingSink()
    result = asyncio.run(loop.run(bad, harness(), EmptyMemoryView(), limits(), sink, seed=1))
    assert result.outcome is RunOutcome.ENV_ERROR
    assert not factory.created


def test_secrets_are_redacted_everywhere() -> None:
    secret = "canary-SECRET-value-4242"  # noqa: S105
    factory = FakeSandboxFactory(TASK.visible_test_command)
    factory.extra_files = {"config.txt": f"token={secret}\napi=sk-abcdefghijklmnopqrstuvwx"}
    rules = [PLAN, tool_reply(call("read_file", path="config.txt")), tool_reply(call("finish", summary=secret))]
    result, sink, provider, store = run(rules, factory=factory, secrets=(secret,))
    assert result.outcome is RunOutcome.FINISHED
    blob = "".join(e.model_dump_json() for e in sink.events)
    blob += "".join(b.decode("utf-8", "replace") for b in store.blobs.values())
    blob += "".join(m.content for r in provider.calls for m in r.messages)
    assert secret not in blob and "sk-abcdefghijklmnop" not in blob
    assert "[REDACTED]" in blob


def test_planning_disabled_makes_no_plan_call() -> None:
    data = harness().model_dump(mode="json")
    data["planning"]["require_plan"] = False
    from evoloop.contracts.harness import HarnessBundle

    h = HarnessBundle.model_validate(data)
    result, sink, provider, _ = run([tool_reply(call("finish", summary="x"))], h=h)
    assert result.outcome is RunOutcome.FINISHED
    assert "plan_created" not in types(sink) and len(provider.calls) == 1


class StubMemory:
    @property
    def snapshot_id(self) -> str | None:
        return "snap-1"

    async def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        item = RetrievedItem(
            item_id="mem-1",
            version=1,
            memory_type=MemoryType.EPISODIC,
            score=0.9,
            text="Ranges in this repo are inclusive.",
        )
        return RetrievalResult(retrieval_id="ret-1", query=query, items=(item,))


def test_retrieval_injects_memory_when_enabled() -> None:
    data = harness().model_dump(mode="json")
    data["retrieval"]["episodic"] = {"enabled": True, "k": 3, "min_score": 0.0, "filters": {}}
    data["workflow"]["phases"].insert(0, {"name": "retrieve", "max_steps": 1})
    from evoloop.contracts.harness import HarnessBundle

    h = HarnessBundle.model_validate(data)
    result, sink, provider, _ = run([PLAN, tool_reply(call("finish", summary="x"))], h=h, memory=StubMemory())
    assert result.outcome is RunOutcome.FINISHED
    ctx = [e for e in sink.events if e.type == "context_retrieved"]
    assert ctx and ctx[0].item_ids == ("mem-1",)
    assert "Ranges in this repo are inclusive." in provider.calls[0].messages[0].content


def test_calls_after_finish_in_same_reply_are_not_executed() -> None:
    rules = [PLAN, tool_reply(call("finish", summary="x"), call("list_dir", path="."))]
    result, sink, _, _ = run(rules)
    assert result.outcome is RunOutcome.FINISHED
    assert sum(1 for e in sink.events if e.type == "tool_invoked") == 1
