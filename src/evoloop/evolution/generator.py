"""Candidate generation: the improver model proposes HarnessPatches for one strategy arm (ADR-024).

The generator turns one piece of evidence (a recurring failure pattern from the experience store, plus related
knowledge) and a parent harness into proposals. What the model sees is limited on purpose:

* only the paths its strategy arm may change (``ALLOWED_PATHS``), with their current values;
* the failure pattern and knowledge statements (train-split material only);
* nothing about how candidates are evaluated: no thresholds, no benchmark, no test tasks. A candidate cannot
  target the evaluation criteria because it never learns them, and they are not addressable anyway (ADR-011).

The model is not asked for a risk level, and it does not decide one: risk always comes from the deterministic
classifier when the archive records the candidate. ``expected_benefit`` and ``expected_cost_usd`` are recorded
for analysis only, never used for promotion or reward. A reply that is not a well-formed patch is rejected here;
a well-formed patch that cannot be applied is recorded by the archive as an invalid candidate.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

from pydantic import ValidationError

from evoloop.analysis.store import Pattern
from evoloop.contracts.enums import FailureCategory, StrategyArm, Workload
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.model import ChatMessage, ChatRequest, ModelConfig, ToolSchema
from evoloop.contracts.patch import HarnessPatch
from evoloop.contracts.protocols import ModelProvider
from evoloop.evolution.patching import ALLOWED_PATHS, parse_pointer

TEXT_LIMIT: Final = 4_000
MAX_KNOWLEDGE: Final = 5

SYSTEM: Final = (
    "You improve the harness (instructions, policies, tools, workflow, retrieval) of a coding agent. You propose "
    "one small, general change as a JSON patch, aimed at the failure pattern you are given. Change only the paths "
    "listed as editable; any other path is refused. Keep the change general: no task ids, file names or code from "
    "particular tasks. Answer only by calling propose_patch."
)

TOOL: Final = ToolSchema(
    name="propose_patch",
    description="Propose one harness change.",
    parameters={
        "type": "object",
        "properties": {
            "ops": {
                "type": "array",
                "minItems": 1,
                "maxItems": 20,
                "items": {
                    "type": "object",
                    "properties": {
                        "op": {"type": "string", "enum": ["replace", "add", "remove"]},
                        "path": {"type": "string", "description": "JSON pointer, e.g. /planning/max_plan_steps"},
                        "value": {"description": "the new value (omit for remove)"},
                    },
                    "required": ["op", "path"],
                },
            },
            "description": {"type": "string", "maxLength": TEXT_LIMIT, "description": "what changes and why"},
            "expected_benefit": {"type": "string", "maxLength": TEXT_LIMIT},
            "expected_cost_usd": {"type": "number", "minimum": 0, "description": "extra cost per run, estimated"},
            "regression_risks": {"type": "array", "items": {"type": "string", "maxLength": TEXT_LIMIT}, "maxItems": 5},
        },
        "required": ["ops", "description", "expected_benefit"],
        "additionalProperties": False,
    },
)


@dataclass(frozen=True)
class Evidence:
    """What a proposal is aimed at: a recurring failure pattern (train-split experiences only)."""

    category: FailureCategory
    experience_ids: tuple[str, ...]
    task_count: int
    lesson: str | None = None
    knowledge: tuple[str, ...] = ()


def evidence_from(patterns: Sequence[Pattern], category: FailureCategory | None = None) -> Evidence | None:
    """The most widespread recurring pattern, of ``category`` if it has any; None if nothing recurs yet."""
    pool = [p for p in patterns if p.category is category] or list(patterns)
    if not pool:
        return None
    top = max(pool, key=lambda p: (len(p.task_ids), len(p.experience_ids), p.cluster_id))
    return Evidence(
        category=top.category,
        experience_ids=top.experience_ids,
        task_count=len(top.task_ids),
        lesson=top.lesson,
        knowledge=tuple(p.lesson for p in patterns if p.lesson and p is not top),
    )


@dataclass(frozen=True)
class Proposal:
    parent_version_hash: str
    strategy: StrategyArm
    patch: HarnessPatch
    description: str
    target_failure_category: FailureCategory
    supporting_experience_ids: tuple[str, ...]
    expected_benefit: str
    expected_cost_usd: float
    regression_risks: tuple[str, ...]
    model_config_hash: str


@dataclass(frozen=True)
class GenerationOutcome:
    proposals: tuple[Proposal, ...]
    rejected: tuple[str, ...]
    """Replies that were not a well-formed patch (never archived: there is no patch to keep)."""
    cost_usd: float = 0.0
    """Measured cost of every model call, rejected replies included."""

    @property
    def cost_per_proposal_usd(self) -> float:
        """Each proposal's share of the measured cost (``Candidate.generation_cost_usd``)."""
        return self.cost_usd / len(self.proposals) if self.proposals else 0.0


def editable_excerpt(bundle: HarnessBundle, arm: StrategyArm) -> str:
    """The editable paths of ``arm`` with their current values in ``bundle``."""
    doc = bundle.model_dump(mode="json")
    lines = []
    for prefix in ALLOWED_PATHS[arm]:
        node: Any = doc
        for seg in parse_pointer(prefix):
            node = node.get(seg) if isinstance(node, dict) else None
        shown = "(absent; use op 'add')" if node is None else json.dumps(node, sort_keys=True)
        lines.append(f"{prefix} = {shown}")
    return "\n".join(lines)


def _text(value: object, limit: int = TEXT_LIMIT) -> str:
    return str(value).strip()[:limit] if value is not None else ""


class CandidateGenerator:
    def __init__(self, provider: ModelProvider, config: ModelConfig) -> None:
        if config.workload is not Workload.IMPROVER:
            raise ValueError("candidate generation needs an improver model config")
        self.provider = provider
        self.config = config

    async def propose(
        self, parent: HarnessBundle, arm: StrategyArm, evidence: Evidence, n: int = 1
    ) -> GenerationOutcome:
        if not evidence.experience_ids:
            raise ValueError("a candidate needs supporting experiences")
        digest = self.config.content_hash()
        proposals: list[Proposal] = []
        rejected: list[str] = []
        spent = 0.0
        for i in range(n):
            earlier = "".join(f"\n- {p.description[:300]}" for p in proposals)
            knowledge = "".join(f"\n- {k[:500]}" for k in evidence.knowledge[:MAX_KNOWLEDGE])
            user = (
                f"Strategy: {arm.value}.\nEditable paths and their current values:\n{editable_excerpt(parent, arm)}\n\n"
                f"Failure pattern: category {evidence.category.value}, {len(evidence.experience_ids)} experiences over "
                f"{evidence.task_count} tasks.\nLesson so far: {evidence.lesson or '(none)'}"
                + (f"\nRelated knowledge:{knowledge}" if knowledge else "")
                + (f"\n\nProposal {i + 1} of {n}; make it different from:{earlier}" if earlier else "")
            )
            request = ChatRequest(
                workload=Workload.IMPROVER,
                model_config_hash=digest,
                messages=(ChatMessage(role="system", content=SYSTEM), ChatMessage(role="user", content=user)),
                tools=(TOOL,),
                seed=self.config.seed,
            )
            response = await self.provider.complete(request)
            spent += response.cost_usd
            calls = [c for c in response.tool_calls if c.name == TOOL.name and c.arguments is not None]
            if not calls:
                rejected.append("no propose_patch call")
                continue
            args = calls[0].arguments or {}
            try:
                patch = HarnessPatch.model_validate({"ops": args.get("ops") or ()})
            except ValidationError as exc:
                rejected.append(f"not a well-formed patch: {exc.errors()[0]['msg']}")
                continue
            description, benefit = _text(args.get("description")), _text(args.get("expected_benefit"))
            if not description or not benefit:
                rejected.append("a proposal needs a description and an expected benefit")
                continue
            raw_cost = args.get("expected_cost_usd")
            cost = (
                max(0.0, float(raw_cost))
                if isinstance(raw_cost, int | float) and not isinstance(raw_cost, bool)
                else 0.0
            )
            raw_risks = args.get("regression_risks")
            risks = tuple(_text(r) for r in (raw_risks if isinstance(raw_risks, list) else [])[:5] if _text(r))
            proposals.append(
                Proposal(
                    parent_version_hash=parent.content_hash(),
                    strategy=arm,
                    patch=patch,
                    description=description,
                    target_failure_category=evidence.category,
                    supporting_experience_ids=evidence.experience_ids,
                    expected_benefit=benefit,
                    expected_cost_usd=cost,
                    regression_risks=risks,
                    model_config_hash=digest,
                )
            )
        return GenerationOutcome(tuple(proposals), tuple(rejected), spent)
