"""The four memory types (spec section 7), retrieval queries/results and memory snapshots."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, TypeAdapter, model_validator

from evoloop.contracts.base import Contract
from evoloop.contracts.enums import (
    FailureCategory,
    MemoryStatus,
    MemoryType,
    RunOutcome,
    StrategyArm,
)
from evoloop.contracts.ids import Identifier, NonNegInt, PosInt, Probability, Timestamp
from evoloop.contracts.skill import ProvenanceRef, Skill

Text = Annotated[str, StringConstraints(min_length=1, max_length=4_000)]


class _MemoryItemBase(Contract):
    item_id: Identifier
    lineage_id: Identifier
    version: PosInt
    status: MemoryStatus = MemoryStatus.ACTIVE
    confidence: Probability
    provenance: tuple[ProvenanceRef, ...] = Field(min_length=1)
    """Every item must trace back to the experiences supporting it."""
    created_by: Identifier
    valid_from: Timestamp
    valid_to: Timestamp | None = None
    supersedes: Identifier | None = None

    @model_validator(mode="after")
    def _validity(self) -> Self:
        if self.valid_to is not None and self.valid_to <= self.valid_from:
            raise ValueError("valid_to must be after valid_from")
        return self


class EpisodicMemoryItem(_MemoryItemBase):
    memory_type: Literal["episodic"] = "episodic"
    trajectory_id: Identifier
    task_id: Identifier
    outcome: RunOutcome
    passed: bool | None = None
    """Graded result for train-split runs; None if not graded."""
    summary: Text


class Applicability(Contract):
    categories: tuple[FailureCategory, ...] = ()
    families: tuple[Identifier, ...] = ()
    tags: tuple[Identifier, ...] = ()


class SemanticKnowledgeItem(_MemoryItemBase):
    memory_type: Literal["semantic"] = "semantic"
    statement: Text
    applicability: Applicability = Applicability()


class ProceduralMemoryItem(_MemoryItemBase):
    memory_type: Literal["procedural"] = "procedural"
    skill: Skill


class ImprovementMemoryItem(_MemoryItemBase):
    memory_type: Literal["improvement"] = "improvement"
    episode_id: Identifier
    strategy: StrategyArm
    summary: Text
    verified_reward: Annotated[float, Field(ge=-1.0, le=1.0)] | None = None
    """Copied from a VerifiedReward record; None while evaluation is pending."""


MemoryItem = Annotated[
    EpisodicMemoryItem | SemanticKnowledgeItem | ProceduralMemoryItem | ImprovementMemoryItem,
    Field(discriminator="memory_type"),
]
MEMORY_ITEM_ADAPTER: TypeAdapter[MemoryItem] = TypeAdapter(MemoryItem)


class RetrievalQuery(Contract):
    text: Annotated[str, StringConstraints(min_length=1, max_length=8_000)]
    memory_types: tuple[MemoryType, ...] = Field(min_length=1)
    filters: dict[Identifier, Identifier] = Field(default_factory=dict)
    k: Annotated[int, Field(ge=1, le=50)] = 5
    min_score: Probability = 0.0
    snapshot_id: Identifier | None = None
    """Restrict retrieval to a frozen memory snapshot (identical conditions in evaluation)."""


class RetrievedItem(Contract):
    item_id: Identifier
    version: PosInt
    memory_type: MemoryType
    score: Probability
    text: Annotated[str, StringConstraints(max_length=4_000)] = ""
    """Rendered content injected into the agent context."""


class RetrievalResult(Contract):
    retrieval_id: Identifier
    query: RetrievalQuery
    items: tuple[RetrievedItem, ...] = ()


class MemorySnapshot(Contract):
    snapshot_id: Identifier
    item_versions: tuple[tuple[Identifier, PosInt], ...]
    item_count: NonNegInt

    @model_validator(mode="after")
    def _count(self) -> Self:
        if self.item_count != len(self.item_versions):
            raise ValueError("item_count mismatch")
        return self
