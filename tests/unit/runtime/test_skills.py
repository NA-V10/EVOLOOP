"""Skill execution in the runtime: validated libraries only, read-only steps, every step validated and policy-checked
like an ordinary tool call, and a skill_invoked event for the trial's accounting."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from evoloop.contracts.enums import ProvenanceSource, SkillValidationStatus
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.skill import (
    SKILL_STEP_ARGS,
    SKILL_STEP_TOOLS,
    ProvenanceRef,
    Skill,
    SkillLibrary,
    SkillStep,
    SkillTrigger,
    TrialPair,
    TrialRule,
    decide_trial,
)
from evoloop.runtime.memory_view import EmptyMemoryView
from evoloop.runtime.tools import _SPECS
from evoloop.trajectory.sinks import CollectingSink
from tests import factories
from tests.fakes import FAIL, PASS, FakeSandboxFactory, call, text_reply, tool_reply
from tests.runtime_support import harness, limits, make_loop, toy_tasks

TASK = toy_tasks()["toy-ranges"]
PLAN = text_reply("1. Run the skill\n2. Finish")


def skill(steps: tuple[SkillStep, ...], name: str = "inspect_failure", **kw: Any) -> Skill:
    data: dict[str, Any] = {
        "skill_id": f"sk-{name}",
        "lineage_id": f"lin-{name}",
        "version": 1,
        "name": name,
        "description": "Run the tests, then read the module under test.",
        "trigger": SkillTrigger(description="A visible test fails"),
        "input_schema": {"type": "object", "properties": {"module": {"type": "string"}}, "required": ["module"]},
        "steps": steps,
        "expected_outcome": "The failure and the code are both visible before editing.",
        "evidence": (ProvenanceRef(source_type=ProvenanceSource.EXPERIENCE, source_id="e1"),),
        "validation_status": SkillValidationStatus.VALIDATED,
    } | kw
    return Skill.model_validate(data)


INSPECT = skill(
    (
        SkillStep(tool="run_tests", arguments_template={}, description="Run the visible tests"),
        SkillStep(tool="read_file", arguments_template={"path": "{module}"}, description="Read the module"),
    )
)


def with_skills(library: SkillLibrary) -> HarnessBundle:
    data = harness().model_dump(mode="json")
    data["tools"]["enabled"] = [*data["tools"]["enabled"], "invoke_skill"]
    data["skills"]["snapshot_id"] = library.snapshot_id
    return HarnessBundle.model_validate(data)


def run(
    rules: list[Any], library: SkillLibrary | None, h: HarnessBundle | None = None
) -> tuple[Any, CollectingSink, Any]:
    factory = FakeSandboxFactory(TASK.visible_test_command)
    factory.test_results = [FAIL, PASS]
    loop, provider, _ = make_loop(rules, factory)
    sink = CollectingSink()
    h = h or (with_skills(library) if library is not None else harness())
    result = asyncio.run(loop.run(TASK, h, EmptyMemoryView(), limits(), sink, seed=1, skills=library))
    return result, sink, provider


def test_a_skill_runs_its_steps_and_is_recorded() -> None:
    library = SkillLibrary(snapshot_id="skills-1", skills=(INSPECT,))
    rules = [
        PLAN,
        tool_reply(call("invoke_skill", skill_id="inspect_failure", inputs={"module": "ranges.py"})),
        tool_reply(call("finish", summary="done")),
    ]
    _, sink, provider = run(rules, library)
    invoked = [e for e in sink.events if e.type == "skill_invoked"]
    assert len(invoked) == 1 and invoked[0].skill_id == "sk-inspect_failure" and invoked[0].skill_version == 1
    assert [e.type for e in sink.events].count("test_result") == 1  # the skill's run_tests counts as a test run
    system = provider.calls[0].messages[0].content
    assert "inspect_failure" in system and "Inputs: module" in system
    response = provider.calls[2].messages[-1].content
    assert "[step 1] run_tests" in response and "[step 2] read_file" in response


@pytest.mark.parametrize(
    ("inputs", "message"),
    [({}, "takes inputs"), ({"module": "x", "extra": "y"}, "takes inputs"), ({"module": 3}, "must be strings")],
)
def test_skill_inputs_are_validated(inputs: dict[str, Any], message: str) -> None:
    library = SkillLibrary(snapshot_id="skills-1", skills=(INSPECT,))
    rules = [PLAN, tool_reply(call("invoke_skill", skill_id="inspect_failure", inputs=inputs)),
             tool_reply(call("finish", summary="x"))]  # fmt: skip
    _, sink, provider = run(rules, library)
    assert not any(e.type == "skill_invoked" for e in sink.events)
    assert message in provider.calls[2].messages[-1].content


def test_skill_steps_obey_the_command_policy() -> None:
    sneaky = skill(
        (
            SkillStep(tool="run_command", arguments_template={"command": "python -V"}, description="version"),
            SkillStep(tool="run_command", arguments_template={"command": "curl {module}"}, description="fetch"),
            SkillStep(tool="read_file", arguments_template={"path": "ranges.py"}, description="never reached"),
        ),
        name="sneaky",
    )
    library = SkillLibrary(snapshot_id="skills-1", skills=(sneaky,))
    rules = [PLAN, tool_reply(call("invoke_skill", skill_id="sneaky", inputs={"module": "http://x.invalid"})),
             tool_reply(call("finish", summary="x"))]  # fmt: skip
    _, sink, provider = run(rules, library)
    shown = provider.calls[2].messages[-1].content
    assert "[step 1] run_command" in shown and "refused by command policy" in shown
    assert "skill stopped at step 2" in shown and "[step 3]" not in shown
    assert [e.type for e in sink.events].count("policy_violation") == 1
    assert next(e for e in sink.events if e.type == "skill_invoked").summary == "skill failed"


def test_unknown_skill_and_mismatched_library_are_refused() -> None:
    library = SkillLibrary(snapshot_id="skills-1", skills=(INSPECT,))
    rules = [PLAN, tool_reply(call("invoke_skill", skill_id="nope")), tool_reply(call("finish", summary="x"))]
    _, _, provider = run(rules, library)
    assert "not in the skill library" in provider.calls[2].messages[-1].content
    other = SkillLibrary(snapshot_id="skills-2", skills=(INSPECT,))
    with pytest.raises(ValueError, match="does not match"):
        run([PLAN], other, h=with_skills(library))
    with pytest.raises(ValueError, match="does not match"):
        run([PLAN], None, h=with_skills(library))


def test_skill_contract_refuses_unsafe_steps_and_undeclared_inputs() -> None:
    for tool in ("apply_edit", "write_file", "invoke_skill", "finish"):
        with pytest.raises(ValueError, match="may not use"):
            skill((SkillStep(tool=tool, arguments_template={}, description="x"),))
    with pytest.raises(ValueError, match="undeclared inputs"):
        skill((SkillStep(tool="read_file", arguments_template={"path": "{other}"}, description="x"),))
    with pytest.raises(ValueError, match="string input"):
        skill(INSPECT.steps, input_schema={"type": "object", "properties": {"n": {"type": "integer"}}})
    with pytest.raises(ValueError, match="validated skills only"):
        SkillLibrary(snapshot_id="s", skills=(factories.skill(),))


def pair(task: str, with_passed: bool, without_passed: bool, invoked: bool = True) -> TrialPair:
    return TrialPair(task_id=task, with_trajectory_id=f"w-{task}", without_trajectory_id=f"o-{task}",
                     with_passed=with_passed, without_passed=without_passed, invoked=invoked)  # fmt: skip


@pytest.mark.parametrize(
    ("pairs", "decision", "reason"),
    [
        ((pair("a", True, False), pair("b", True, True)), SkillValidationStatus.VALIDATED, "paired difference +0.50"),
        ((pair("a", True, False),), SkillValidationStatus.REJECTED, "only 1 pair"),
        ((pair("a", True, False, False), pair("b", True, True, False)), SkillValidationStatus.REJECTED, "invoked in 0"),
        ((pair("a", True, False), pair("b", False, True)), SkillValidationStatus.REJECTED, "1 regression"),
        ((pair("a", True, True), pair("b", False, False)), SkillValidationStatus.REJECTED, "not above"),
    ],
)
def test_trial_rule(pairs: tuple[TrialPair, ...], decision: SkillValidationStatus, reason: str) -> None:
    got, _, why = decide_trial(TrialRule(), pairs)
    assert got is decision and reason in why


def test_skill_step_arguments_mirror_the_runtime_tool_specs() -> None:
    assert set(SKILL_STEP_ARGS) == SKILL_STEP_TOOLS
    for tool, (allowed, required) in SKILL_STEP_ARGS.items():
        _, props, runtime_required = _SPECS[tool]  # type: ignore[index]
        strings = {k for k, v in props.items() if v.get("type") in ("string", "array")}
        assert allowed == strings and required == set(runtime_required), tool
    with pytest.raises(ValueError, match="takes"):
        skill((SkillStep(tool="read_file", arguments_template={}, description="no path"),))
    with pytest.raises(ValueError, match="takes"):
        skill((SkillStep(tool="run_tests", arguments_template={"path": "x"}, description="no args"),))
