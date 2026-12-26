"""Constrained scalar types shared by contracts."""

from __future__ import annotations

import os
import time
from typing import Annotated

from pydantic import AwareDatetime, Field, StringConstraints

ContentHash = Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]
"""Content address produced by :meth:`Contract.content_hash` or artifact hashing."""

ArtifactRef = ContentHash
"""Reference to a blob in the content-addressed artifact store."""

Identifier = Annotated[str, StringConstraints(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:\-]*$")]
"""Opaque identifier (UUIDv7 strings in persistence, readable slugs in fixtures)."""

GitSha = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{7,40}$")]

Summary = Annotated[str, StringConstraints(max_length=280)]
"""Short human-readable summary; never chain-of-thought."""

Rationale = Annotated[str, StringConstraints(min_length=1, max_length=500)]
"""Concise, observable justification for an action (one or two sentences)."""

Probability = Annotated[float, Field(ge=0.0, le=1.0)]
NonNegFloat = Annotated[float, Field(ge=0.0)]
NonNegInt = Annotated[int, Field(ge=0)]
PosInt = Annotated[int, Field(ge=1)]

Timestamp = AwareDatetime
"""Timezone-aware timestamp; naive datetimes are rejected."""


def new_id(prefix: str = "") -> str:
    """UUIDv7 string (RFC 9562): 48-bit unix-ms timestamp, version 7, variant 10, random remainder.

    Time-ordered, so database indexes stay append-mostly. ``prefix`` is optional and only for readability.
    """
    ms = time.time_ns() // 1_000_000
    rand = int.from_bytes(os.urandom(10), "big")
    value = (ms & ((1 << 48) - 1)) << 80 | 0x7 << 76 | (rand >> 66 & 0xFFF) << 64 | 0b10 << 62 | rand & ((1 << 62) - 1)
    h = f"{value:032x}"
    return f"{prefix}{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


__all__ = [
    "ArtifactRef",
    "ContentHash",
    "GitSha",
    "Identifier",
    "NonNegFloat",
    "NonNegInt",
    "PosInt",
    "Probability",
    "Rationale",
    "Summary",
    "Timestamp",
    "new_id",
]
