"""LLM classifier (architecture.md section 4.4, step 3): structured diagnosis against the fixed taxonomy.

The model answers through one tool call, ``report_diagnosis``, whose arguments are validated here:

* every cited event must exist in the trajectory; citations that do not are dropped, and a diagnosis left with no
  citation is rejected;
* if none of the remaining citations is of a type plausible for the claimed category, confidence is capped at
  :data:`IMPLAUSIBLE_CAP`;
* an LLM diagnosis is a hypothesis: its confidence never exceeds :data:`LLM_CAP`, and it cannot override the
  attribution gate (an environment fault stays the environment's).

The prompt holds only what the agent itself saw (events of a train or skill-trial run) and the train-split grade.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from evoloop.analysis.extractors import Finding
from evoloop.contracts.enums import AnalyzerSource, Attribution, ExperienceKind, FailureCategory, Workload
from evoloop.contracts.events import TRAJECTORY_EVENT_ADAPTER, TrajectoryEvent
from evoloop.contracts.experience import EvidenceRef, Experience
from evoloop.contracts.ids import new_id
from evoloop.contracts.model import ChatMessage, ChatRequest, ModelConfig, ToolSchema
from evoloop.contracts.protocols import ModelProvider
from evoloop.contracts.trajectory import Trajectory

LLM_CAP = 0.7
IMPLAUSIBLE_CAP = 0.3
PROMPT_CHARS = 24_000

PLAUSIBLE: dict[FailureCategory, frozenset[str]] = {
    FailureCategory.PLANNING: frozenset({"plan_created", "task_received", "task_completed", "tool_invoked"}),
    FailureCategory.REPO_UNDERSTANDING: frozenset({"tool_invoked", "tool_response", "file_modified"}),
    FailureCategory.CONTEXT_RETRIEVAL: frozenset({"context_retrieved", "tool_invoked", "tool_response"}),
    FailureCategory.TOOL_SELECTION: frozenset(
        {"tool_selected", "tool_invoked", "policy_violation", "error_encountered"}
    ),
    FailureCategory.INCORRECT_MODIFICATION: frozenset({"file_modified", "test_result", "tool_invoked"}),
    FailureCategory.TEST_INTERPRETATION: frozenset({"test_executed", "test_result", "task_completed"}),
    FailureCategory.RECOVERY: frozenset({"error_encountered", "recovery_attempted", "tool_response", "test_result"}),
    FailureCategory.INEFFICIENT_WORKFLOW: frozenset({"tool_invoked", "tool_selected", "model_call", "task_completed"}),
}

SYSTEM = (
    "You diagnose runs of a coding agent. Classify the main failure or inefficiency using exactly one category "
    "from the fixed taxonomy, cite the events (by seq) that show it, state a root-cause hypothesis and plausible "
    "alternatives, and propose one short, general lesson that would help on other tasks (no task-specific code or "
    "file names). Be calibrated: you are proposing a hypothesis, not a verdict. Answer only by calling "
    "report_diagnosis."
)

TOOL = ToolSchema(
    name="report_diagnosis",
    description="Report the diagnosis of the run.",
    parameters={
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": [k.value for k in ExperienceKind]},
            "category": {"type": ["string", "null"], "enum": [*(c.value for c in FailureCategory), None]},
            "root_cause_hypothesis": {"type": "string", "maxLength": 2000},
            "alternatives": {"type": "array", "items": {"type": "string", "maxLength": 2000}, "maxItems": 5},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "lesson": {"type": ["string", "null"], "maxLength": 2000},
            "evidence": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {"seq": {"type": "integer"}, "note": {"type": "string", "maxLength": 500}},
                    "required": ["seq"],
                },
            },
        },
        "required": ["kind", "category", "root_cause_hypothesis", "confidence", "evidence"],
        "additionalProperties": False,
    },
)


@dataclass(frozen=True)
class ClassifierOutcome:
    experience: Experience | None
    rejected: str = ""
    """Why no experience was produced (empty when one was)."""
    capped: bool = False


def render_event(event: TrajectoryEvent) -> str:
    data: dict[str, Any] = TRAJECTORY_EVENT_ADAPTER.dump_python(event, mode="json")
    for key in ("trajectory_id", "ts", "seq", "type"):
        data.pop(key, None)
    body = json.dumps({k: v for k, v in data.items() if v not in (None, "", (), [])}, ensure_ascii=False)
    return f"[{event.seq}] {event.type} {body[:600]}"


def render(trajectory: Trajectory, graded: bool | None, findings: list[Finding]) -> str:
    lines = [render_event(e) for e in trajectory.events]
    text = "\n".join(lines)
    if len(text) > PROMPT_CHARS:  # keep the start and the end, where plans and outcomes are
        half = PROMPT_CHARS // 2
        text = text[:half] + "\n[... events omitted ...]\n" + text[-half:]
    grade = {True: "passed", False: "failed", None: "not graded"}[graded]
    found = "\n".join(f"- {f.signal} (events {list(f.seqs)})" for f in findings) or "- none"
    return (
        f"Run outcome: {trajectory.outcome}; graded result: {grade}.\n"
        f"Deterministic findings:\n{found}\n\nEvents (seq, type, fields):\n{text}"
    )


class LlmClassifier:
    def __init__(self, provider: ModelProvider, config: ModelConfig) -> None:
        if config.workload is not Workload.ANALYZER:
            raise ValueError("the classifier needs an analyzer model config")
        self.provider = provider
        self.config = config

    async def classify(
        self, trajectory: Trajectory, graded: bool | None, findings: list[Finding], gate: Attribution
    ) -> ClassifierOutcome:
        request = ChatRequest(
            workload=Workload.ANALYZER,
            model_config_hash=self.config.content_hash(),
            messages=(
                ChatMessage(role="system", content=SYSTEM),
                ChatMessage(role="user", content=render(trajectory, graded, findings)),
            ),
            tools=(TOOL,),
            seed=self.config.seed,
        )
        response = await self.provider.complete(request)
        calls = [c for c in response.tool_calls if c.name == TOOL.name and c.arguments is not None]
        if not calls:
            return ClassifierOutcome(None, "no report_diagnosis call")
        return validate(trajectory, calls[0].arguments or {}, gate)


def validate(trajectory: Trajectory, args: dict[str, Any], gate: Attribution) -> ClassifierOutcome:
    by_seq = {e.seq: e for e in trajectory.events}
    raw = args.get("evidence")
    cited: list[EvidenceRef] = []
    for item in raw if isinstance(raw, list) else []:
        seq = item.get("seq") if isinstance(item, dict) else None
        if isinstance(seq, int) and not isinstance(seq, bool) and seq in by_seq:
            note = str(item.get("note", ""))[:500]
            cited.append(EvidenceRef(trajectory_id=trajectory.trajectory_id, seq=seq, note=note))
    if not cited:
        return ClassifierOutcome(None, "no citation refers to an event of this trajectory")
    try:
        kind = ExperienceKind(str(args.get("kind")))
        category = None if args.get("category") is None else FailureCategory(args["category"])
        confidence = min(float(args.get("confidence", 0.0)), LLM_CAP)
    except (ValueError, TypeError) as exc:
        return ClassifierOutcome(None, f"invalid field: {exc}")
    capped = False
    plausible = PLAUSIBLE.get(category) if category is not None else None
    if plausible is not None and not any(by_seq[c.seq].type in plausible for c in cited):
        confidence, capped = min(confidence, IMPLAUSIBLE_CAP), True
    attribution = Attribution.MODEL if kind is ExperienceKind.SUCCESS else gate
    try:
        experience = Experience(
            experience_id=new_id(),
            trajectory_id=trajectory.trajectory_id,
            kind=kind,
            category=category,
            attribution=attribution,
            evidence=tuple(cited),
            root_cause_hypothesis=str(args.get("root_cause_hypothesis", ""))[:2000] or "unspecified",
            alternatives=tuple(str(a)[:2000] for a in args.get("alternatives") or () if str(a).strip())[:5],
            confidence=max(0.0, confidence),
            lesson=(str(args["lesson"])[:2000] or None) if args.get("lesson") else None,
            analyzer=AnalyzerSource.LLM,
        )
    except ValidationError as exc:
        return ClassifierOutcome(None, f"diagnosis violates the Experience contract: {exc.error_count()} error(s)")
    return ClassifierOutcome(experience, capped=capped)
