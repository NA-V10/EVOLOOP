"""HarnessPatch: a restricted RFC 6902 subset over HarnessBundle paths. Application lives in evoloop.evolution."""

from __future__ import annotations

import json
from typing import Annotated, Final, Literal, Self

from pydantic import Field, JsonValue, StringConstraints, model_validator

from evoloop.contracts.base import Contract

MAX_VALUE_CHARS: Final = 16_000
"""Size limit of one op's value (compact JSON). The bundle's own field limits apply as well, after application."""

JsonPointer = Annotated[str, StringConstraints(min_length=2, max_length=256, pattern=r"^(/[^/]+)+$")]


class PatchOp(Contract):
    op: Literal["replace", "add", "remove"]
    path: JsonPointer
    value: JsonValue = None

    @model_validator(mode="after")
    def _value_rules(self) -> Self:
        if self.op == "remove" and self.value is not None:
            raise ValueError("'remove' takes no value")
        if len(json.dumps(self.value, separators=(",", ":"))) > MAX_VALUE_CHARS:
            raise ValueError(f"op value exceeds {MAX_VALUE_CHARS} characters")
        return self


class HarnessPatch(Contract):
    ops: tuple[PatchOp, ...] = Field(min_length=1, max_length=20)
