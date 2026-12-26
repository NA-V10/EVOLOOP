"""Declarative skills (ADR-002): steps over existing sandboxed tools, never generated code."""

from __future__ import annotations

from typing import Annotated, Any, Self

from pydantic import Field, StringConstraints, model_validator

from evoloop.contracts.base import Contract
from evoloop.contracts.enums import FailureCategory, ProvenanceRelation, ProvenanceSource, SkillValidationStatus
from evoloop.contracts.ids import Identifier, PosInt
from evoloop.contracts.tools import ToolName

Text = Annotated[str, StringConstraints(min_length=1, max_length=2_000)]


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
    def _no_recursion(self) -> Self:
        bad = {s.tool for s in self.steps} & {"invoke_skill", "finish"}
        if bad:
            raise ValueError(f"skill steps may not use {sorted(bad)}")
        return self
