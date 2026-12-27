"""Declarative skills (ADR-002): steps over existing sandboxed tools, never generated code.

A skill is untrusted data (it may come from a model). It can only chain *read-only and verification* tools
(:data:`SKILL_STEP_TOOLS`): no edits, no nested skills, no ``finish`` (ADR-023). Its inputs are flat strings declared in
``input_schema``; step argument templates may reference only declared inputs, as ``{name}``.
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Final, Self

from pydantic import Field, StringConstraints, model_validator

from evoloop.contracts.base import Contract
from evoloop.contracts.enums import FailureCategory, ProvenanceRelation, ProvenanceSource, SkillValidationStatus
from evoloop.contracts.ids import Identifier, PosInt
from evoloop.contracts.tools import ToolName

Text = Annotated[str, StringConstraints(min_length=1, max_length=2_000)]

SKILL_STEP_TOOLS: Final[frozenset[str]] = frozenset(
    {"list_dir", "read_file", "search", "run_tests", "run_command", "git_status", "git_diff"}
)
"""Tools a skill step may use. Edits stay with the agent, where every change is visible and attributable."""
SKILL_STEP_ARGS: Final[dict[str, tuple[frozenset[str], frozenset[str]]]] = {
    # tool: (allowed argument names, required argument names); mirrors runtime/tools.py (a test checks it)
    "list_dir": (frozenset({"path"}), frozenset()),
    "read_file": (frozenset({"path"}), frozenset({"path"})),
    "search": (frozenset({"pattern", "path"}), frozenset({"pattern"})),
    "run_tests": (frozenset(), frozenset()),
    "run_command": (frozenset({"command"}), frozenset({"command"})),
    "git_status": (frozenset(), frozenset()),
    "git_diff": (frozenset({"path"}), frozenset()),
}
"""String-valued arguments a skill step may template (integers such as line ranges are not templatable)."""
PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]{0,63})\}")
INPUT_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


def skill_inputs(input_schema: dict[str, Any]) -> tuple[frozenset[str], frozenset[str]]:
    """(declared, required) input names of a skill's flat, string-only input schema; ValueError if malformed."""
    if input_schema.get("type") != "object" or set(input_schema) - {"type", "properties", "required"}:
        raise ValueError("input_schema must be {type: object, properties: {...}, required: [...]}")
    props = input_schema.get("properties", {})
    if not isinstance(props, dict) or len(props) > 8:
        raise ValueError("input_schema.properties must be an object with at most 8 inputs")
    for name, spec in props.items():
        ok_spec = isinstance(spec, dict) and spec.get("type") == "string" and set(spec) <= {"type", "description"}
        if not INPUT_NAME.match(str(name)) or not ok_spec:
            raise ValueError(f"skill input {name!r} must be a string input with an optional description")
    required = input_schema.get("required", [])
    if not isinstance(required, list) or not set(required) <= set(props):
        raise ValueError("input_schema.required must list declared inputs")
    return frozenset(props), frozenset(required)


class ProvenanceRef(Contract):
    source_type: ProvenanceSource
    source_id: Identifier
    relation: ProvenanceRelation = ProvenanceRelation.DERIVED_FROM


class SkillTrigger(Contract):
    description: Text
    categories: tuple[FailureCategory, ...] = ()
    families: tuple[Identifier, ...] = ()
    keywords: tuple[Annotated[str, StringConstraints(min_length=1, max_length=64)], ...] = ()


class SkillStep(Contract):
    tool: ToolName
    arguments_template: dict[Identifier, Annotated[str, StringConstraints(max_length=2_000)]]
    """Values may reference skill inputs as ``{input_name}``."""
    description: Text


class Skill(Contract):
    skill_id: Identifier
    lineage_id: Identifier
    version: PosInt
    name: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{2,63}$")]
    description: Text
    trigger: SkillTrigger
    input_schema: dict[str, Any]
    steps: tuple[SkillStep, ...] = Field(min_length=1, max_length=20)
    expected_outcome: Text
    evidence: tuple[ProvenanceRef, ...] = Field(min_length=1)
    validation_status: SkillValidationStatus = SkillValidationStatus.PROPOSED
    known_limitations: tuple[Text, ...] = ()

    @model_validator(mode="after")
    def _safe_steps(self) -> Self:
        bad = {s.tool for s in self.steps} - SKILL_STEP_TOOLS
        if bad:
            raise ValueError(f"skill steps may not use {sorted(bad)}; allowed: {sorted(SKILL_STEP_TOOLS)}")
        declared, _ = skill_inputs(self.input_schema)
        for step in self.steps:
            allowed, required = SKILL_STEP_ARGS[step.tool]
            keys = set(step.arguments_template)
            if keys - allowed or required - keys:
                raise ValueError(
                    f"step {step.tool} takes {sorted(allowed)} (required: {sorted(required)}), got {sorted(keys)}"
                )
            for value in step.arguments_template.values():
                unknown = set(PLACEHOLDER.findall(value)) - declared
                if unknown:
                    raise ValueError(f"step {step.tool} references undeclared inputs {sorted(unknown)}")
        return self


class SkillLibrary(Contract):
    """The skills an agent run may invoke: exactly the contents of one skill snapshot (validated skills only), or,
    for the with-skill arm of a trial, those plus the one skill under trial (``trial_of``)."""

    snapshot_id: Identifier
    skills: tuple[Skill, ...] = ()
    trial_of: Identifier | None = None

    @model_validator(mode="after")
    def _validated_and_unique(self) -> Self:
        for s in self.skills:
            ok = s.validation_status is SkillValidationStatus.VALIDATED or (
                s.validation_status is SkillValidationStatus.IN_TRIAL and s.skill_id == self.trial_of
            )
            if not ok:
                raise ValueError("a skill library holds validated skills only (plus the one skill under trial)")
        if self.trial_of is not None and not any(s.skill_id == self.trial_of for s in self.skills):
            raise ValueError("a trial library must contain the skill under trial")
        ids = [s.skill_id for s in self.skills]
        names = [s.name for s in self.skills]
        if len(set(ids)) != len(ids) or len(set(names)) != len(names):
            raise ValueError("duplicate skill id or name in the library")
        return self

    def get(self, skill_id: str) -> Skill | None:
        return next((s for s in self.skills if s.skill_id == skill_id or s.name == skill_id), None)


class TrialPair(Contract):
    """One task run twice with the same seed and limits: with the skill available, and without it."""

    task_id: Identifier
    with_trajectory_id: Identifier
    without_trajectory_id: Identifier
    with_passed: bool
    without_passed: bool
    invoked: bool
    """Whether the with-skill run actually invoked the skill."""


class TrialRule(Contract):
    """Pre-registered decision rule for a skill trial (frozen per experiment; its hash is recorded)."""

    min_pairs: PosInt = 2
    min_invocations: PosInt = 1
    min_diff: Annotated[float, Field(ge=-1.0, le=1.0)] = 0.0
    """Validated only if mean(with) - mean(without) is strictly greater than this."""
    max_regressions: Annotated[int, Field(ge=0)] = 0
    """Pairs where the run with the skill failed and the run without it passed."""


class SkillTrial(Contract):
    trial_id: Identifier
    skill_id: Identifier
    skill_version: PosInt
    rule: TrialRule
    pairs: tuple[TrialPair, ...]
    paired_diff: Annotated[float, Field(ge=-1.0, le=1.0)]
    regressions: Annotated[int, Field(ge=0)]
    invocations: Annotated[int, Field(ge=0)]
    decision: SkillValidationStatus
    reason: Text

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.decision not in (SkillValidationStatus.VALIDATED, SkillValidationStatus.REJECTED):
            raise ValueError("a trial decides validated or rejected")
        n = len(self.pairs)
        diff = (
            0.0 if n == 0 else (sum(p.with_passed for p in self.pairs) - sum(p.without_passed for p in self.pairs)) / n
        )
        if abs(diff - self.paired_diff) > 1e-9:
            raise ValueError("paired_diff does not match the pairs")
        if self.regressions != sum(p.without_passed and not p.with_passed for p in self.pairs):
            raise ValueError("regressions do not match the pairs")
        if self.invocations != sum(p.invoked for p in self.pairs):
            raise ValueError("invocations do not match the pairs")
        if len({p.task_id for p in self.pairs}) != n:
            raise ValueError("each trial task is paired once")
        return self


def decide_trial(rule: TrialRule, pairs: tuple[TrialPair, ...]) -> tuple[SkillValidationStatus, float, str]:
    """The pre-registered rule: enough pairs, the skill was used, success strictly improved, no regressions."""
    n = len(pairs)
    diff = 0.0 if n == 0 else (sum(p.with_passed for p in pairs) - sum(p.without_passed for p in pairs)) / n
    regressions = sum(p.without_passed and not p.with_passed for p in pairs)
    invocations = sum(p.invoked for p in pairs)
    if n < rule.min_pairs:
        return SkillValidationStatus.REJECTED, diff, f"only {n} pair(s), the rule needs {rule.min_pairs}"
    if invocations < rule.min_invocations:
        return (
            SkillValidationStatus.REJECTED,
            diff,
            f"invoked in {invocations} run(s), the rule needs {rule.min_invocations}",
        )
    if regressions > rule.max_regressions:
        return (
            SkillValidationStatus.REJECTED,
            diff,
            f"{regressions} regression(s), at most {rule.max_regressions} allowed",
        )
    if not diff > rule.min_diff:
        return SkillValidationStatus.REJECTED, diff, f"paired difference {diff:+.2f} is not above {rule.min_diff:+.2f}"
    return SkillValidationStatus.VALIDATED, diff, f"paired difference {diff:+.2f} over {n} pairs, no regression"
