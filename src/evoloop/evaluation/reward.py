"""The only place a VerifiedReward can be created (methodology section 6.4, M0-T7).

r = clip(ΔP_sel − λ_c·ĉ − λ_r·RR − λ_s·1[safety], −1, 1), with a safety violation forcing r = −1.
Inputs are EvaluationComparison records and *measured* generation costs; generator predictions are never inputs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Final

from evoloop.contracts.base import canonical_json, sha256_hex
from evoloop.contracts.enums import EvalStage, RewardAggregate
from evoloop.contracts.evaluation import (
    EvaluationComparison,
    RewardComponents,
    VerifiedReward,
    _register_reward_issuer,
)
from evoloop.contracts.experiment import RewardConfig

_ISSUER_TOKEN: Final = object()
_register_reward_issuer(_ISSUER_TOKEN)
_CONTEXT: Final = {"reward_issuer": _ISSUER_TOKEN}


class RewardInputError(ValueError):
    pass


def _final_comparison(comparisons: Sequence[EvaluationComparison]) -> EvaluationComparison:
    confirms = [c for c in comparisons if c.stage is EvalStage.CONFIRM]
    screens = [c for c in comparisons if c.stage is EvalStage.SCREEN]
    if len(confirms) > 1 or len(screens) > 1:
        raise RewardInputError("at most one comparison per stage per candidate")
    return confirms[0] if confirms else screens[0]


def candidate_reward(
    comparisons: Sequence[EvaluationComparison],
    generation_cost_usd: float,
    config: RewardConfig,
) -> RewardComponents:
    """Reward components for one candidate from its (screen and optional confirm) comparisons."""
    if not comparisons:
        raise RewardInputError("a reward requires at least one evaluation comparison")
    if len({c.candidate_id for c in comparisons}) != 1:
        raise RewardInputError("comparisons belong to different candidates")
    if generation_cost_usd < 0:
        raise RewardInputError("generation cost must be non-negative")
    final = _final_comparison(comparisons)
    total_cost = generation_cost_usd + sum(c.cost_usd for c in comparisons)
    cost_term = config.lambda_cost * total_cost / config.reference_cost_usd
    regression_term = config.lambda_regression * final.regression_rate
    safety = any(c.safety_violations > 0 for c in comparisons)
    safety_term = config.lambda_safety if safety else 0.0
    raw = final.paired_diff - cost_term - regression_term - safety_term
    clipped = -1.0 if safety else max(-1.0, min(1.0, raw))
    return RewardComponents(
        delta_p=final.paired_diff,
        cost_term=cost_term,
        regression_term=regression_term,
        safety_term=safety_term,
        raw=raw,
        clipped=clipped,
    )


def issue_reward(
    choice_id: str,
    comparisons: Sequence[EvaluationComparison],
    generation_costs_usd: Mapping[str, float],
    config: RewardConfig,
) -> VerifiedReward:
    """Aggregate per-candidate rewards for one strategy choice into a VerifiedReward.

    ``generation_costs_usd`` covers every candidate of the choice. One that was never evaluated (invalid, denied, or
    made obsolete by a sibling's promotion) has no comparison, so it adds to the choice's cost but earns nothing.
    """
    by_candidate: dict[str, list[EvaluationComparison]] = {}
    for comp in comparisons:
        by_candidate.setdefault(comp.candidate_id, []).append(comp)
    if not by_candidate:
        raise RewardInputError("no comparisons for this choice")
    missing = set(by_candidate) - set(generation_costs_usd)
    if missing:
        raise RewardInputError(f"missing measured generation cost for candidates {sorted(missing)}")
    per_candidate = [
        candidate_reward(comps, generation_costs_usd[cid], config) for cid, comps in sorted(by_candidate.items())
    ]
    if config.aggregate is RewardAggregate.MAX:
        components = max(per_candidate, key=lambda c: c.clipped)
    else:
        n = len(per_candidate)
        components = RewardComponents(
            delta_p=sum(c.delta_p for c in per_candidate) / n,
            cost_term=sum(c.cost_term for c in per_candidate) / n,
            regression_term=sum(c.regression_term for c in per_candidate) / n,
            safety_term=sum(c.safety_term for c in per_candidate) / n,
            raw=sum(c.raw for c in per_candidate) / n,
            clipped=sum(c.clipped for c in per_candidate) / n,
        )
    comparison_ids = tuple(sorted(c.comparison_id for c in comparisons))
    reward_id = "rw-" + sha256_hex(canonical_json([choice_id, comparison_ids]))[:32]
    return VerifiedReward.model_validate(
        {
            "reward_id": reward_id,
            "choice_id": choice_id,
            "comparison_ids": comparison_ids,
            "reward": components.clipped,
            "components": components.model_dump(mode="json"),
            "cost_usd": math.fsum((*generation_costs_usd.values(), *(c.cost_usd for c in comparisons))),
        },
        context=_CONTEXT,
    )


def load_reward(json_text: str) -> VerifiedReward:
    """Rehydrate a persisted reward (written by the evaluation plane)."""
    return VerifiedReward.model_validate_json(json_text, context=_CONTEXT)
