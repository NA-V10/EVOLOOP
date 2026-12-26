"""Constrained scalar types shared by contracts."""

from __future__ import annotations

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
]
