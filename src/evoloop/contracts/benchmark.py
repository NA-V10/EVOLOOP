"""Public benchmark manifest format and split assignment records.

Only public task metadata appears here. Hidden tests and reference solutions are referenced from the sealed store.
"""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal, Self

from pydantic import Field, SerializerFunctionWrapHandler, StringConstraints, model_serializer, model_validator

from evoloop.contracts.base import Contract
from evoloop.contracts.enums import Slice, Split
from evoloop.contracts.ids import ContentHash, Identifier
from evoloop.contracts.task import RepositoryRef

SemVer = Annotated[str, StringConstraints(pattern=r"^\d+\.\d+\.\d+$")]


class BenchmarkTask(Contract):
    task_id: Identifier
    repository: RepositoryRef
    family: Identifier
    difficulty: Literal["easy", "medium", "hard"]
    tags: tuple[Identifier, ...] = ()
    spec_sha256: ContentHash | None = None
    """Hash of the task's public spec (``benchmark.identity.spec_digest``)."""
    bundle_sha256: ContentHash | None = None
    """Hash of the task's sealed bundle: hidden tests, reference solution and expected test ids."""

    @model_validator(mode="after")
    def _both_pins_or_none(self) -> Self:
        if (self.spec_sha256 is None) != (self.bundle_sha256 is None):
            raise ValueError("spec_sha256 and bundle_sha256 belong together")
        return self

    @model_serializer(mode="wrap")
    def _omit_absent_pins(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Entries made before the pins existed keep their hash (the evobench-pilot 0.1.0 manifest)."""
        out: dict[str, Any] = handler(self)
        return {k: v for k, v in out.items() if v is not None or k not in ("spec_sha256", "bundle_sha256")}


class BenchmarkManifest(Contract):
    """Frozen benchmark version. Its content hash is the benchmark identity used in experiment configs."""

    schema_version: Literal["benchmark/1"] = "benchmark/1"
    name: Identifier
    version: SemVer
    tasks: tuple[BenchmarkTask, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_task_ids(self) -> Self:
        ids = [t.task_id for t in self.tasks]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate task_id in benchmark manifest")
        if len({t.spec_sha256 is None for t in self.tasks}) > 1:
            raise ValueError("either all tasks pin their spec and sealed bundle, or none does")
        return self

    @property
    def pinned(self) -> bool:
        """Whether the content hash covers task statements and sealed bundles."""
        return all(t.spec_sha256 is not None for t in self.tasks)


class SplitFractions(Contract):
    """Target fractions of tasks per split (achieved approximately, because whole repositories are assigned)."""

    train: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.38
    selection: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.20
    test: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.42

    @model_validator(mode="after")
    def _sum_to_one(self) -> Self:
        if not math.isclose(self.train + self.selection + self.test, 1.0, abs_tol=1e-9):
            raise ValueError("split fractions must sum to 1")
        return self


class SplitSpec(Contract):
    seed: int
    fractions: SplitFractions = SplitFractions()
    heldout_family: Identifier | None = None
    """Family present only in the test split (family-held-out slice)."""


class SplitEntry(Contract):
    task_id: Identifier
    repository: Identifier
    split: Split | None
    slice: Slice = Slice.DEFAULT
    excluded_reason: str | None = None

    @model_validator(mode="after")
    def _excluded_xor_split(self) -> Self:
        if (self.split is None) == (self.excluded_reason is None):
            raise ValueError("an entry is either assigned to a split or excluded with a reason")
        if self.slice is Slice.FAMILY_HELDOUT and self.split is not Split.TEST:
            raise ValueError("family_heldout slice exists only in the test split")
        return self


class SplitAssignment(Contract):
    manifest_hash: ContentHash
    spec_hash: ContentHash
    repo_splits: dict[Identifier, Split]
    entries: tuple[SplitEntry, ...]
