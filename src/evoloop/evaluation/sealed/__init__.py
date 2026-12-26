"""Sealed evaluation material (ADR-004). Unreachable from the learning plane by import-linter contract.

Types here are intentionally *not* shared contracts, so learning-plane code cannot even name them.
"""

from __future__ import annotations

from evoloop.contracts.base import Contract
from evoloop.contracts.ids import ContentHash, Identifier


class SealedTaskRecord(Contract):
    task_id: Identifier
    hidden_tests_ref: ContentHash
    reference_patch_ref: ContentHash
    sha256: ContentHash


__all__ = ["SealedTaskRecord"]
