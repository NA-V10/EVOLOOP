"""EvoLoop data contracts: the only module every other EvoLoop module may depend on.

Import concrete types from their submodules (``evoloop.contracts.harness`` etc.); this package intentionally
re-exports only the base utilities.
"""

from evoloop.contracts.base import Contract, canonical_json, sha256_hex

__all__ = ["Contract", "canonical_json", "sha256_hex"]
