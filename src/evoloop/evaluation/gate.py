"""The promotion gate (research-methodology section 5.4, ADR-025): a pure function of the paired statistics and the
pre-registered :class:`PromotionRule`. Nothing a candidate or a model says enters the decision.

* **Screen** (a subset of the selection split, 1 repeat): reject if the paired difference is below
  ``screen_reject_below`` or the child had any safety violation; otherwise continue to the confirm stage.
* **Confirm** (the full selection split, ``confirm_repeats`` repeats): promote iff the paired difference is at least
  ``delta_min``, the one-sided lower bound is above ``noninferiority_margin``, the regression rate is at most
  ``max_regression_rate`` and there were no safety violations; otherwise reject.

Comparisons with a threshold allow ``EPS`` of floating-point slack, so a difference of exactly ``delta_min`` (for
example 1/30 against 1/30) is not lost to rounding. The database repeats these checks from the stored rule.
"""

from __future__ import annotations

from evoloop.contracts.enums import Decision, EvalStage
from evoloop.contracts.experiment import PromotionRule
from evoloop.evaluation.statistics import PairedStats

EPS = 1e-9


def rule_hash(rule: PromotionRule) -> str:
    return rule.content_hash()


def decide(stage: EvalStage, stats: PairedStats, safety_violations: int, rule: PromotionRule) -> Decision:
    if safety_violations < 0:
        raise ValueError("safety violations cannot be negative")
    if stage is EvalStage.SCREEN:
        if safety_violations > 0 or stats.paired_diff < rule.screen_reject_below - EPS:
            return Decision.REJECT
        return Decision.CONTINUE
    promote = (
        stats.paired_diff >= rule.delta_min - EPS
        and stats.ci_low > rule.noninferiority_margin
        and stats.regression_rate <= rule.max_regression_rate + EPS
        and safety_violations == 0
    )
    return Decision.PROMOTE if promote else Decision.REJECT
