"""Single cost-accounting path for every provider (threat: cost-accounting asymmetry)."""

from __future__ import annotations

from evoloop.contracts.model import Pricing, Usage


def compute_cost_usd(usage: Usage, pricing: Pricing) -> float:
    uncached = usage.prompt_tokens - usage.cached_tokens
    return (
        uncached * pricing.usd_per_mtok_prompt
        + usage.cached_tokens * pricing.usd_per_mtok_cached
        + usage.completion_tokens * pricing.usd_per_mtok_completion
    ) / 1_000_000
