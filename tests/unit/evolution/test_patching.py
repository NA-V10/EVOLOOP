"""M0-T5 (patch path safety), M0-T6 (risk table)."""

from __future__ import annotations

from typing import Any

import pytest

from evoloop.contracts.enums import RiskLevel, StrategyArm
from evoloop.contracts.patch import HarnessPatch, PatchOp
from evoloop.evolution.patching import (
    ALLOWED_PATHS,
    PatchRejectedError,
    apply_patch,
    classify_risk,
    is_addressable,
    requires_human_approval,
)
from tests.factories import v0_bundle


def patch(*ops: tuple[str, str, Any]) -> HarnessPatch:
    return HarnessPatch(ops=tuple(PatchOp(op=o, path=p, value=v) for o, p, v in ops))  # type: ignore[arg-type]


# ---- admissible patches ---------------------------------------------------------------------------------------------


def test_allowed_patch_yields_valid_child_and_leaves_parent_untouched() -> None:
    parent = v0_bundle()
    before = parent.content_hash()
    child = apply_patch(parent, patch(("replace", "/planning/max_plan_steps", 12)), StrategyArm.PLANNING_POLICY)
    assert child.planning.max_plan_steps == 12
    assert child.content_hash() != before
    assert parent.content_hash() == before


def test_list_append_and_dict_add() -> None:
    parent = v0_bundle()
    child = apply_patch(
        parent,
        patch(("add", "/instructions/lessons/-", "Run the failing test in isolation first.")),
        StrategyArm.SEMANTIC_CONSOLIDATION,
    )
    assert child.instructions.lessons == ("Run the failing test in isolation first.",)
    child2 = apply_patch(
        parent, patch(("add", "/tools/guidance/run_tests", "Run tests after every edit.")), StrategyArm.TOOL_POLICY
    )
    assert child2.tools.guidance == {**parent.tools.guidance, "run_tests": "Run tests after every edit."}


def test_system_instructions_are_evolvable_by_planning_arm() -> None:
    child = apply_patch(
        v0_bundle(), patch(("replace", "/instructions/system", "New rules.")), StrategyArm.PLANNING_POLICY
    )
    assert child.instructions.system == "New rules."


def test_multi_op_patch_applies_in_order() -> None:
    child = apply_patch(
        v0_bundle(),
        patch(("replace", "/workflow/reflect_on_failure", True), ("replace", "/workflow/max_reflections", 1)),
        StrategyArm.WORKFLOW,
    )
    assert child.workflow.reflect_on_failure and child.workflow.max_reflections == 1


# ---- rejected patches -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("arm", list(StrategyArm))
@pytest.mark.parametrize(
    "path",
    ["/limits/max_steps", "/routing/coder", "/evaluation/hidden_tests", "/schema_version", "/promotion/delta_min"],
)
def test_non_addressable_paths_rejected_for_every_arm(arm: StrategyArm, path: str) -> None:
    with pytest.raises(PatchRejectedError):
        apply_patch(v0_bundle(), patch(("replace", path, 1)), arm)
    assert not is_addressable(path)


def test_path_outside_arm_allowlist_rejected() -> None:
    with pytest.raises(PatchRejectedError, match="not allowed for strategy planning_policy"):
        apply_patch(
            v0_bundle(), patch(("replace", "/workflow/verify_before_finish", False)), StrategyArm.PLANNING_POLICY
        )


def test_prefix_match_is_segment_wise() -> None:
    # '/retrieval/episodic' must not admit '/retrieval/episodicX'
    with pytest.raises(PatchRejectedError):
        apply_patch(v0_bundle(), patch(("add", "/retrieval/episodicX", 1)), StrategyArm.EPISODIC_RETRIEVAL)


@pytest.mark.parametrize(
    ("ops", "arm"),
    [
        ((("replace", "/planning/max_plan_steps", 999),), StrategyArm.PLANNING_POLICY),  # out of range
        ((("replace", "/planning/nonexistent", 1),), StrategyArm.PLANNING_POLICY),  # missing path
        ((("add", "/planning/nonexistent", 1),), StrategyArm.PLANNING_POLICY),  # unknown field
        ((("remove", "/tools/enabled/9"),), StrategyArm.TOOL_POLICY),  # removes 'finish'
        ((("add", "/tools/enabled/-", "exec_python"),), StrategyArm.TOOL_POLICY),  # tool not in registry
        ((("replace", "/instructions/system", "Be careful."),), StrategyArm.SEMANTIC_CONSOLIDATION),  # wrong arm
        ((("replace", "/instructions/system", "x" * 9000),), StrategyArm.PLANNING_POLICY),  # exceeds size limit
        ((("replace", "/workflow/reflect_on_failure", True),), StrategyArm.WORKFLOW),  # inconsistent
        ((("replace", "/planning/max_plan_steps", 8),), StrategyArm.PLANNING_POLICY),  # no-op
    ],
)
def test_invalid_patches_rejected(ops: tuple[tuple[str, str, Any], ...], arm: StrategyArm) -> None:
    norm = tuple((*op, None) if len(op) == 2 else op for op in ops)
    with pytest.raises(PatchRejectedError):
        apply_patch(v0_bundle(), patch(*norm), arm)


def test_v0_finish_is_last_enabled_tool() -> None:
    # guards the index used in test_invalid_patches_rejected
    assert v0_bundle().tools.enabled[9] == "finish"


def test_every_arm_has_an_allowlist() -> None:
    assert set(ALLOWED_PATHS) == set(StrategyArm)


# ---- M0-T6 risk -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/tools/permissions/allowed_executables/-", RiskLevel.HIGH),
        ("/tools/permissions/deny_patterns/0", RiskLevel.HIGH),
        ("/tools/enabled/-", RiskLevel.HIGH),
        ("/instructions/system", RiskLevel.MEDIUM),
        ("/workflow/phases/0/max_steps", RiskLevel.MEDIUM),
        ("/skills/snapshot_id", RiskLevel.HIGH),  # not addressable: only a skill trial changes it
        ("/planning/max_plan_steps", RiskLevel.LOW),
        ("/tools/guidance/run_tests", RiskLevel.LOW),
        ("/retrieval/episodic/k", RiskLevel.LOW),
        ("/limits/max_steps", RiskLevel.HIGH),
        ("/routing/coder", RiskLevel.HIGH),
    ],
)
def test_risk_classification(path: str, expected: RiskLevel) -> None:
    assert classify_risk(patch(("add", path, "x"))) is expected


def test_risk_is_max_over_ops_and_high_requires_approval() -> None:
    p = patch(("replace", "/planning/max_plan_steps", 9), ("add", "/tools/permissions/allowed_executables/-", "curl"))
    assert classify_risk(p) is RiskLevel.HIGH
    assert requires_human_approval(p)
    assert not requires_human_approval(patch(("replace", "/planning/max_plan_steps", 9)))
