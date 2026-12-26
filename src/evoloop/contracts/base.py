"""Base class and canonical serialisation for all EvoLoop data contracts.

Every contract is frozen (attribute assignment raises) and strict about unknown fields. Sequences are tuples so
that contract instances are deeply immutable except for mapping fields, which are never mutated by EvoLoop code.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel, ConfigDict


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace, UTF-8, NaN/Infinity forbidden."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Contract(BaseModel):
    """Base for every typed data contract exchanged between EvoLoop modules."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_default=True,
        protected_namespaces=(),
        ser_json_inf_nan="strings",
    )

    def canonical_json(self) -> str:
        return canonical_json(self.model_dump(mode="json"))

    def content_hash(self) -> str:
        """Content address of this contract: ``sha256:<hex>`` over its canonical JSON."""
        return "sha256:" + sha256_hex(self.canonical_json())
