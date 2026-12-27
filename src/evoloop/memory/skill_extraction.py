"""Skill extraction: an LLM proposes a declarative skill for a recurring pattern (architecture.md section 4.5).

The model answers through one tool call, ``propose_skill``. Its output is untrusted: it becomes a :class:`Skill` only if
it passes the contract (read-only step tools, per-tool arguments, declared string inputs, ADR-023). A proposal is
nothing more than a candidate: it reaches an agent only after a paired skill trial validates it.

The prompt holds the pattern (category, lesson, how often it recurred) and the events of up to two example runs
(what the agent saw). Never hidden tests: skill extraction runs on train-split material only.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from evoloop.analysis.classifier import render_event
from evoloop.analysis.store import Pattern
from evoloop.contracts.enums import ProvenanceRelation, ProvenanceSource, RunPurpose, Workload
from evoloop.contracts.ids import new_id
from evoloop.contracts.model import ChatMessage, ChatRequest, ModelConfig, ToolSchema
from evoloop.contracts.protocols import ModelProvider
from evoloop.contracts.skill import SKILL_STEP_ARGS, ProvenanceRef, Skill
from evoloop.contracts.trajectory import Trajectory

EXAMPLE_CHARS = 6_000
LEARNABLE = (RunPurpose.TRAIN, RunPurpose.SKILL_TRIAL)

SYSTEM = (
    "You design reusable skills for a coding agent. A skill is a short, general procedure of read-only steps that "
    "helps the agent avoid a failure pattern seen across several tasks. Steps may use only these tools and "
    "arguments: "
    + "; ".join(f"{t}({', '.join(sorted(a)) or 'no arguments'})" for t, (a, _) in sorted(SKILL_STEP_ARGS.items()))
    + ". Argument values are strings and may reference the skill's inputs as {name}; run_command takes one command "
    "line, split into arguments without a shell. Do not hard-code file names, identifiers or code from the examples: "
    "take what varies as inputs. Answer only by calling propose_skill."
)

TOOL = ToolSchema(
    name="propose_skill",
    description="Propose one reusable skill.",
    parameters={
        "type": "object",
        "properties": {
            "name": {"type": "string", "pattern": "^[a-z][a-z0-9_]{2,63}$"},
            "description": {"type": "string", "maxLength": 2000},
            "when": {"type": "string", "maxLength": 2000, "description": "when the agent should use it"},
            "keywords": {"type": "array", "items": {"type": "string", "maxLength": 64}, "maxItems": 8},
            "inputs": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
            "steps": {
                "type": "array",
                "minItems": 1,
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "properties": {
                        "tool": {"type": "string", "enum": sorted(SKILL_STEP_ARGS)},
                        "arguments": {"type": "object", "additionalProperties": {"type": "string"}},
                        "description": {"type": "string", "maxLength": 2000},
                    },
                    "required": ["tool", "description"],
                },
            },
            "expected_outcome": {"type": "string", "maxLength": 2000},
            "limitations": {"type": "array", "items": {"type": "string", "maxLength": 2000}, "maxItems": 5},
        },
        "required": ["name", "description", "when", "steps", "expected_outcome"],
        "additionalProperties": False,
    },
)


@dataclass(frozen=True)
class ExtractionOutcome:
    skill: Skill | None
    rejected: str = ""
    model_config_hash: str = ""


def render_examples(examples: Sequence[Trajectory]) -> str:
    out = []
    for i, t in enumerate(examples[:2], 1):
        text = "\n".join(render_event(e) for e in t.events)
        if len(text) > EXAMPLE_CHARS:
            text = text[: EXAMPLE_CHARS // 2] + "\n[... events omitted ...]\n" + text[-EXAMPLE_CHARS // 2 :]
        out.append(f"Example run {i} (outcome {t.outcome}):\n{text}")
    return "\n\n".join(out) or "(no example runs)"


def build_skill(args: dict[str, Any], pattern: Pattern, skill_id: str) -> Skill:
    """The contract decides what is acceptable; this only maps the tool arguments onto it."""
    inputs = [str(i) for i in args.get("inputs") or ()]
    evidence = [ProvenanceRef(source_type=ProvenanceSource.CLUSTER, source_id=pattern.cluster_id)]
    evidence += [
        ProvenanceRef(source_type=ProvenanceSource.EXPERIENCE, source_id=e, relation=ProvenanceRelation.SUPPORTS)
        for e in pattern.experience_ids
    ]
    return Skill.model_validate(
        {
            "skill_id": skill_id,
            "lineage_id": skill_id,
            "version": 1,
            "name": args.get("name"),
            "description": args.get("description"),
            "trigger": {
                "description": args.get("when"),
                "categories": [pattern.category.value],
                "keywords": [str(k)[:64] for k in args.get("keywords") or () if str(k).strip()][:8],
            },
            "input_schema": {
                "type": "object",
                "properties": {name: {"type": "string"} for name in inputs},
                "required": inputs,
            },
            "steps": [
                {
                    "tool": s.get("tool") if isinstance(s, dict) else None,
                    "arguments_template": (s.get("arguments") or {}) if isinstance(s, dict) else {},
                    "description": s.get("description") if isinstance(s, dict) else None,
                }
                for s in args.get("steps") or ()
            ],
            "expected_outcome": args.get("expected_outcome"),
            "evidence": [r.model_dump(mode="json") for r in evidence],
            "known_limitations": [str(x) for x in args.get("limitations") or () if str(x).strip()][:5],
        }
    )


class SkillExtractor:
    def __init__(self, provider: ModelProvider, config: ModelConfig, *, id_factory: Callable[[], str] = new_id) -> None:
        if config.workload is not Workload.SKILL_EXTRACTOR:
            raise ValueError("the skill extractor needs a skill_extractor model config")
        self.provider = provider
        self.config = config
        self._new_id = id_factory

    async def propose(self, pattern: Pattern, examples: Sequence[Trajectory] = ()) -> ExtractionOutcome:
        digest = self.config.content_hash()
        if any(t.purpose not in LEARNABLE for t in examples):
            raise ValueError("skill extraction uses train or skill-trial runs only")
        request = ChatRequest(
            workload=Workload.SKILL_EXTRACTOR,
            model_config_hash=digest,
            messages=(
                ChatMessage(role="system", content=SYSTEM),
                ChatMessage(
                    role="user",
                    content=(
                        f"Failure pattern: category {pattern.category.value}, seen in {len(pattern.experience_ids)} "
                        f"runs over {len(pattern.task_ids)} tasks.\nLesson so far: {pattern.lesson or '(none)'}\n\n"
                        + render_examples(examples)
                    ),
                ),
            ),
            tools=(TOOL,),
            seed=self.config.seed,
        )
        response = await self.provider.complete(request)
        calls = [c for c in response.tool_calls if c.name == TOOL.name and c.arguments is not None]
        if not calls:
            return ExtractionOutcome(None, "no propose_skill call", digest)
        try:
            skill = build_skill(calls[0].arguments or {}, pattern, self._new_id())
        except ValidationError as exc:
            first = exc.errors()[0]
            return ExtractionOutcome(None, f"proposal violates the Skill contract: {first['msg']}", digest)
        return ExtractionOutcome(skill, "", digest)
