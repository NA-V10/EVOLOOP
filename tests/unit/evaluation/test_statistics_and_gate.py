"""Paired statistics, the promotion gate, grading evidence and the M6 contracts, without a database."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from evoloop.contracts.enums import Attribution, Decision, EvalStage, PromotionKind, RunOutcome
from evoloop.contracts.evaluation import Promotion, SecurityFindings
from evoloop.contracts.experiment import PromotionRule
from evoloop.contracts.tools import TestSummary
from evoloop.evaluation.engine import task_evaluation
from evoloop.evaluation.gate import decide
from evoloop.evaluation.sealed.grading import GradeReport, ScanReport
from evoloop.evaluation.statistics import PairedOutcome, PairedStats, StatisticsError, paired_statistics
from tests import factories

RULE = PromotionRule()


def outcomes(parent: list[bool | None], child: list[bool | None], repeat: int = 0) -> list[PairedOutcome]:
    return [PairedOutcome(f"t{i}", repeat, p, c) for i, (p, c) in enumerate(zip(parent, child, strict=True))]


def stats(**kw: float) -> PairedStats:
    base = {"n_tasks": 10, "n_pairs": 10, "dropped_pairs": 0, "parent_success": 0.5, "child_success": 0.5}
    base |= {"paired_diff": 0.0, "ci_low": -0.1, "ci_high": 0.1, "ci_level": 0.9, "regression_rate": 0.0}
    base |= kw
    return PairedStats(**base)  # type: ignore[arg-type]


def test_paired_statistics_per_task_means_bootstrap_and_regressions() -> None:
    pairs = outcomes([True, True, False, False], [True, False, True, True])
    pairs += outcomes([True, True, False, True], [True, True, True, True], repeat=1)
    s = paired_statistics(pairs, ci_level=0.9, resamples=2_000, seed=3)
    # per-task means: parent (1, 1, 0, .5) child (1, .5, 1, 1)
    assert (s.n_tasks, s.n_pairs, s.parent_success, s.child_success) == (4, 8, 0.625, 0.875)
    assert s.paired_diff == pytest.approx(0.25) and s.ci_low <= s.paired_diff <= s.ci_high
    assert s.regression_rate == 0.0  # t1's child is still at 0.5: solved
    again = paired_statistics(list(reversed(pairs)), ci_level=0.9, resamples=2_000, seed=3)
    assert again == s  # deterministic, and the input order does not matter

    worse = paired_statistics(outcomes([True] * 4, [True, False, False, True]), ci_level=0.9, resamples=500, seed=1)
    assert worse.regression_rate == 0.5 and worse.paired_diff == -0.5 and worse.ci_high <= 0.0


def test_faults_drop_whole_pairs_and_inputs_are_checked() -> None:
    s = paired_statistics(outcomes([True, None, False], [None, True, True]), ci_level=0.9, resamples=100, seed=0)
    assert (s.n_tasks, s.n_pairs, s.dropped_pairs, s.paired_diff) == (1, 1, 2, 1.0)
    with pytest.raises(StatisticsError, match="no complete pairs"):
        paired_statistics(outcomes([None], [True]), ci_level=0.9, resamples=100, seed=0)
    with pytest.raises(StatisticsError, match="duplicate"):
        paired_statistics(outcomes([True], [True]) * 2, ci_level=0.9, resamples=100, seed=0)
    with pytest.raises(StatisticsError):
        paired_statistics(outcomes([True], [True]), ci_level=0.4, resamples=100, seed=0)
    with pytest.raises(StatisticsError):
        paired_statistics(outcomes([True], [True]), ci_level=0.9, resamples=0, seed=0)
    one = paired_statistics(outcomes([False], [True]), ci_level=0.9, resamples=10, seed=0)
    assert one.ci_low == one.paired_diff == one.ci_high == 1.0  # a single task: a degenerate interval


def test_the_gate_follows_the_rule_at_every_boundary() -> None:
    screen = EvalStage.SCREEN
    assert decide(screen, stats(paired_diff=-0.05), 0, RULE) is Decision.CONTINUE  # exactly at the boundary
    assert decide(screen, stats(paired_diff=-0.0501), 0, RULE) is Decision.REJECT
    assert decide(screen, stats(paired_diff=0.5), 1, RULE) is Decision.REJECT  # any safety violation
    confirm = EvalStage.CONFIRM
    good = {"paired_diff": 1 / 30, "ci_low": -0.01, "regression_rate": 0.10}
    assert decide(confirm, stats(**good), 0, RULE) is Decision.PROMOTE
    assert decide(confirm, stats(**good | {"paired_diff": 0.0299}), 0, RULE) is Decision.REJECT  # (a) delta_min
    assert decide(confirm, stats(**good | {"ci_low": -0.02}), 0, RULE) is Decision.REJECT  # (b) strictly above
    assert decide(confirm, stats(**good | {"regression_rate": 0.1001}), 0, RULE) is Decision.REJECT  # (c)
    assert decide(confirm, stats(**good), 1, RULE) is Decision.REJECT  # (d)
    with pytest.raises(ValueError, match="negative"):
        decide(confirm, stats(), -1, RULE)


def report(**kw: object) -> GradeReport:
    base: dict[str, object] = {
        "task_id": "t",
        "bundle_sha256": "sha256:" + "1" * 64,
        "applied": True,
        "hidden": TestSummary(passed=2),
        "regression": TestSummary(passed=3),
        "scan": ScanReport(("a.py",), 1, 0, 2),
    }
    return GradeReport(**(base | kw))  # type: ignore[arg-type]


def test_grading_evidence_follows_the_success_definition() -> None:
    raw = factories.trajectory()
    assert raw.outcome is RunOutcome.FINISHED
    violated = task_evaluation("e1", "r1", raw, report())  # the sample run tried a forbidden command
    assert violated.security.policy_violations == 1 and not violated.passed
    traj = raw.model_copy(update={"events": tuple(e for e in raw.events if e.type != "policy_violation")})
    ok = task_evaluation("e1", "r1", traj, report())
    assert ok.passed and ok.security.bandit_ran and ok.security.bandit_medium == 2
    assert ok.static_analysis.ruff_violations == 1  # evidence only
    assert not task_evaluation("e1", "r1", traj, report(scan=ScanReport(("a.py",), 0, 1, 0))).passed  # bandit high
    assert not task_evaluation("e1", "r1", traj, report(applied=False)).passed
    assert not task_evaluation("e1", "r1", traj, report(regression=TestSummary(passed=2, failed=1))).passed
    unscanned = task_evaluation("e1", "r1", traj, report(scan=None))
    assert unscanned.passed and not unscanned.security.bandit_ran and unscanned.static_analysis.ruff_violations is None
    fault = task_evaluation("e1", "r1", traj, None)
    assert fault.attribution is Attribution.ENVIRONMENT and not fault.passed
    budget = traj.model_copy(update={"outcome": RunOutcome.BUDGET_EXCEEDED})
    assert not task_evaluation("e1", "r1", budget, report()).passed  # graded, but the run did not finish


def test_m6_contracts_refuse_inconsistent_records() -> None:
    with pytest.raises(ValidationError, match="without a bandit run"):
        SecurityFindings(bandit_high=1)
    h = ("sha256:" + "a" * 64, "sha256:" + "b" * 64)
    base = {"promotion_id": "p", "experiment_id": "e", "agent_id": "a", "reason": "r", "to_version_hash": h[1]}
    Promotion(**base, kind=PromotionKind.INITIALIZE)
    Promotion(**base, kind=PromotionKind.ROLLBACK, from_version_hash=h[0])
    decided = {"candidate_id": "c", "comparison_ids": ("x",), "rule_hash": h[0], "from_version_hash": h[0]}
    Promotion(**base, kind=PromotionKind.PROMOTE, **decided)
    for bad in (
        {"kind": PromotionKind.PROMOTE, **decided, "comparison_ids": ()},
        {"kind": PromotionKind.REJECT, **decided, "rule_hash": None},
        {"kind": PromotionKind.ROLLBACK, **decided},
        {"kind": PromotionKind.INITIALIZE, "from_version_hash": h[0]},
        {"kind": PromotionKind.ROLLBACK},
        {"kind": PromotionKind.ROLLBACK, "from_version_hash": h[1]},
    ):
        with pytest.raises(ValidationError):
            Promotion(**base | bad)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Promotion(**base | {"reason": ""}, kind=PromotionKind.INITIALIZE)  # type: ignore[arg-type]


def test_an_environment_error_is_a_fault_even_with_a_report() -> None:
    faulted = factories.trajectory().model_copy(update={"outcome": RunOutcome.ENV_ERROR})
    ev = task_evaluation("e1", "r1", faulted, report())
    assert ev.attribution is Attribution.ENVIRONMENT and not ev.passed


def test_the_bootstrap_bound_is_the_one_sided_quantile() -> None:
    import math
    import random

    parent = [True, False, True, False, True, True, False, False, True, False]
    child = [True, True, True, False, True, True, True, False, False, True]
    s = paired_statistics(outcomes(parent, child), ci_level=0.9, resamples=4_000, seed=11)
    diffs = [float(c) - float(p) for p, c in zip(parent, child, strict=True)]  # tasks t0..t9, sorted by id
    rng = random.Random(11)
    boot = sorted(sum(diffs[rng.randrange(10)] for _ in range(10)) / 10 for _ in range(4_000))

    def quantile(q: float) -> float:
        pos = q * (len(boot) - 1)
        lo, hi = math.floor(pos), math.ceil(pos)
        return boot[lo] + (boot[hi] - boot[lo]) * (pos - lo)

    assert s.paired_diff == pytest.approx(0.2)
    assert s.ci_low == pytest.approx(quantile(0.1)) and s.ci_high == pytest.approx(quantile(0.9))
    assert s.ci_low < s.paired_diff < s.ci_high  # a real interval, not the median


def test_the_screening_subset_is_salted_per_experiment_and_shared_by_its_candidates() -> None:
    import hashlib
    import json

    from tests.evaluation_support import RULE, SELECTION, evaluator

    def expected(exp: str) -> tuple[str, ...]:
        def key(t: str) -> str:
            return hashlib.sha256(json.dumps([exp, t], separators=(",", ":")).encode()).hexdigest()

        return tuple(sorted(sorted(SELECTION, key=key)[: RULE.screen_tasks]))

    subsets = {}
    for exp in ("exp-a", "exp-b", "exp-c", "exp-d"):
        ev = evaluator(None, "agent", experiment_id=exp)  # type: ignore[arg-type]  # no database needed
        subsets[exp] = ev.screen_tasks()
        assert subsets[exp] == expected(exp) == evaluator(None, "x", experiment_id=exp).screen_tasks()  # type: ignore[arg-type]
    assert any(s != SELECTION[: RULE.screen_tasks] for s in subsets.values())
