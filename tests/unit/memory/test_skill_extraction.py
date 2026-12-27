"""The skill extractor turns a model proposal into a Skill only if the contract accepts it."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from evoloop.analysis.store import Pattern
from evoloop.contracts.enums import FailureCategory, ProvenanceSource, RunPurpose, SkillValidationStatus, Workload
from evoloop.contracts.model import ModelConfig, Pricing, ToolCallRequest
from evoloop.memory.skill_extraction import SkillExtractor
from evoloop.runtime.providers.fake import FakeProvider, FakeRule, FakeScript
from tests import factories

CFG = ModelConfig(
    workload=Workload.SKILL_EXTRACTOR,
    provider="fake",
    model_id="fake-skill-1",
    pricing=Pricing(version="t", usd_per_mtok_prompt=0.0, usd_per_mtok_completion=0.0, usd_per_mtok_cached=0.0),
)
PATTERN = Pattern(
    cluster_id="c1",
    category=FailureCategory.TEST_INTERPRETATION,
    experience_ids=("e1", "e2", "e3"),
    trajectory_ids=("t1", "t2", "t3"),
    task_ids=("a", "b"),
    lesson="Do not finish while visible tests fail.",
)
GOOD: dict[str, Any] = {
    "name": "check_tests_before_finish",
    "description": "Run the tests and show the diff, so the agent sees what still fails before finishing.",
    "when": "Before calling finish after editing code",
    "keywords": ["finish", "tests"],
    "inputs": ["module"],
    "steps": [
        {"tool": "run_tests", "description": "Run the visible tests"},
        {"tool": "git_diff", "arguments": {"path": "{module}"}, "description": "Show the change to the module"},
    ],
    "expected_outcome": "Failing tests are seen before finishing.",
    "limitations": ["Does not fix anything by itself"],
}


def extract(args: dict[str, Any] | None, examples: tuple[Any, ...] = ()) -> Any:
    calls = () if args is None else (ToolCallRequest(call_id="c", name="propose_skill", arguments=args),)
    provider = FakeProvider(FakeScript(rules=(FakeRule(tool_calls=calls),)), CFG)
    outcome = asyncio.run(SkillExtractor(provider, CFG, id_factory=lambda: "s-1").propose(PATTERN, examples))
    return outcome, provider


def test_a_valid_proposal_becomes_a_proposed_skill_with_evidence() -> None:
    outcome, provider = extract(GOOD, (factories.trajectory(),))
    skill = outcome.skill
    assert skill is not None and skill.validation_status is SkillValidationStatus.PROPOSED
    assert skill.trigger.categories == (FailureCategory.TEST_INTERPRETATION,)
    assert {(r.source_type, r.source_id) for r in skill.evidence} == {
        (ProvenanceSource.CLUSTER, "c1"),
        (ProvenanceSource.EXPERIENCE, "e1"),
        (ProvenanceSource.EXPERIENCE, "e2"),
        (ProvenanceSource.EXPERIENCE, "e3"),
    }
    prompt = provider.calls[0].messages[1].content
    assert "test_interpretation" in prompt and "Example run 1" in prompt
    assert outcome.model_config_hash == CFG.content_hash()


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"steps": [{"tool": "apply_edit", "arguments": {"path": "x"}, "description": "edit"}]}, "may not use"),
        ({"steps": [{"tool": "read_file", "arguments": {"path": "{nope}"}, "description": "x"}]}, "undeclared"),
        ({"steps": [{"tool": "read_file", "description": "no path"}]}, "takes"),
        ({"name": "Bad Name"}, "pattern"),
        ({"inputs": ["bad-name"]}, "string input"),
    ],
)
def test_unsafe_or_malformed_proposals_are_rejected(change: dict[str, Any], reason: str) -> None:
    outcome, _ = extract(GOOD | change)
    assert outcome.skill is None and reason in outcome.rejected


def test_no_tool_call_and_wrong_inputs() -> None:
    assert extract(None)[0].rejected == "no propose_skill call"
    pilot = factories.trajectory().model_copy(update={"purpose": RunPurpose.PILOT})
    with pytest.raises(ValueError, match="train or skill-trial"):
        extract(GOOD, (pilot,))
    coder = CFG.model_copy(update={"workload": Workload.CODER})
    with pytest.raises(ValueError, match="skill_extractor"):
        SkillExtractor(FakeProvider(FakeScript(rules=(FakeRule(),)), coder), coder)
