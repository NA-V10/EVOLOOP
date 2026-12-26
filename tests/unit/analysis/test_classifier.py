"""The LLM classifier is a hypothesis generator: its output is validated, capped and never overrides the gate."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from evoloop.analysis.analyzer import Analyzer
from evoloop.analysis.classifier import IMPLAUSIBLE_CAP, LLM_CAP, LlmClassifier, render, validate
from evoloop.contracts.enums import AnalyzerSource, Attribution, ExperienceKind, FailureCategory, Workload
from evoloop.contracts.model import ModelConfig, Pricing, ToolCallRequest
from evoloop.runtime.providers.fake import FakeProvider, FakeRule, FakeScript
from tests.golden import Golden, goldens

ANALYZER = ModelConfig(
    workload=Workload.ANALYZER,
    provider="fake",
    model_id="fake-analyzer-1",
    pricing=Pricing(version="t", usd_per_mtok_prompt=0.0, usd_per_mtok_completion=0.0, usd_per_mtok_cached=0.0),
)
BY_NAME = {g.name: g for g in goldens()}


def seq_of(g: Golden, event_type: str) -> int:
    return next(e.seq for e in g.trajectory.events if e.type == event_type)


def diagnosis(**overrides: Any) -> dict[str, Any]:
    args: dict[str, Any] = {
        "kind": "failure",
        "category": "test_interpretation",
        "root_cause_hypothesis": "declared success without re-running the tests after the last edit",
        "alternatives": ["tests were slow"],
        "confidence": 0.95,
        "lesson": "Re-run the visible tests after the final edit before finishing.",
        "evidence": [{"seq": 1, "note": "finish"}],
    }
    return args | overrides


def classifier(args: dict[str, Any] | None) -> LlmClassifier:
    calls = () if args is None else (ToolCallRequest(call_id="c1", name="report_diagnosis", arguments=args),)
    script = FakeScript(rules=(FakeRule(tool_calls=calls, finish_reason="tool_calls" if calls else "stop"),))
    return LlmClassifier(FakeProvider(script, ANALYZER), ANALYZER)


def test_valid_diagnosis_is_kept_with_confidence_capped() -> None:
    g = BY_NAME["unverified_finish"]
    seq = seq_of(g, "task_completed")
    outcome = validate(g.trajectory, diagnosis(evidence=[{"seq": seq}]), Attribution.MODEL)
    assert outcome.experience is not None and not outcome.capped
    assert outcome.experience.confidence == LLM_CAP
    assert outcome.experience.analyzer is AnalyzerSource.LLM
    assert outcome.experience.category is FailureCategory.TEST_INTERPRETATION


def test_citations_of_nonexistent_events_are_dropped_and_none_left_is_rejected() -> None:
    g = BY_NAME["unverified_finish"]
    seq = seq_of(g, "task_completed")
    kept = validate(g.trajectory, diagnosis(evidence=[{"seq": 9999}, {"seq": seq}]), Attribution.MODEL)
    assert kept.experience is not None and [r.seq for r in kept.experience.evidence] == [seq]
    for bad in ([{"seq": 9999}], [], "seq 3", [{"seq": True}], [{"seq": "3"}]):
        outcome = validate(g.trajectory, diagnosis(evidence=bad), Attribution.MODEL)
        assert outcome.experience is None and outcome.rejected


def test_implausible_evidence_caps_confidence() -> None:
    g = BY_NAME["unverified_finish"]
    seq = seq_of(g, "plan_created")  # a plan is no evidence of misreading tests
    outcome = validate(g.trajectory, diagnosis(evidence=[{"seq": seq}]), Attribution.MODEL)
    assert outcome.capped and outcome.experience is not None
    assert outcome.experience.confidence == IMPLAUSIBLE_CAP


def test_classifier_cannot_override_the_environment_gate() -> None:
    g = BY_NAME["sandbox_failure"]
    seq = seq_of(g, "error_encountered")
    outcome = validate(g.trajectory, diagnosis(category="recovery", evidence=[{"seq": seq}]), Attribution.ENVIRONMENT)
    assert outcome.experience is not None and outcome.experience.attribution is Attribution.ENVIRONMENT


@pytest.mark.parametrize(
    "overrides",
    [{"kind": "nonsense"}, {"category": "astrology"}, {"confidence": "high"}, {"kind": None}],
)
def test_malformed_fields_are_rejected(overrides: dict[str, Any]) -> None:
    g = BY_NAME["unverified_finish"]
    seq = seq_of(g, "task_completed")
    outcome = validate(g.trajectory, diagnosis(evidence=[{"seq": seq}], **overrides), Attribution.MODEL)
    assert outcome.experience is None and outcome.rejected


def test_analyzer_appends_validated_llm_diagnosis() -> None:
    g = BY_NAME["unverified_finish"]
    seq = seq_of(g, "task_completed")
    report = asyncio.run(
        Analyzer(classifier=classifier(diagnosis(evidence=[{"seq": seq}]))).report(g.trajectory, g.graded)
    )
    llm = [d for d in report.diagnoses if d.signal is None]
    assert len(llm) == 1 and llm[0].model_config_hash == ANALYZER.content_hash()
    deterministic = {(d.signal, d.experience.category, d.experience.attribution) for d in report.diagnoses if d.signal}
    assert deterministic == set(g.expected)


def test_analyzer_without_a_tool_call_keeps_only_deterministic_findings() -> None:
    g = BY_NAME["unverified_finish"]
    report = asyncio.run(Analyzer(classifier=classifier(None)).report(g.trajectory, g.graded))
    assert report.classifier is not None and report.classifier.rejected
    assert all(d.signal is not None for d in report.diagnoses)


def test_prompt_is_bounded_and_carries_no_hidden_grading_detail() -> None:
    g = BY_NAME["incomplete_fix"]
    text = render(g.trajectory, g.graded, [])
    assert "graded result: failed" in text
    assert "hidden" not in text.lower()


def test_classifier_requires_an_analyzer_config() -> None:
    coder = ANALYZER.model_copy(update={"workload": Workload.CODER})
    with pytest.raises(ValueError, match="analyzer"):
        LlmClassifier(FakeProvider(FakeScript(rules=(FakeRule(),)), coder), coder)


def test_success_diagnosis_is_attributed_to_the_model() -> None:
    g = BY_NAME["clean_success"]
    seq = seq_of(g, "task_completed")
    args = diagnosis(kind="success", category=None, evidence=[{"seq": seq}])
    outcome = validate(g.trajectory, args, Attribution.ENVIRONMENT)
    assert outcome.experience is not None and outcome.experience.kind is ExperienceKind.SUCCESS
    assert outcome.experience.attribution is Attribution.MODEL
