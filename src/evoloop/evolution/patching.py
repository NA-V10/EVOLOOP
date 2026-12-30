"""HarnessPatch application, path allow-lists per strategy arm and deterministic risk classification.

Rules (M0-T5, M0-T6):
* A patch may only address paths under the allow-list of the strategy arm that generated it.
* Paths outside the HarnessBundle schema (e.g. ``/limits``, ``/routing``, ``/evaluation/...``) are not addressable;
  model routing and execution limits are experiment conditions, not harness components.
* The patched bundle must re-validate as a HarnessBundle and must differ from its parent.
* Risk is classified from the paths touched, independent of the generator's own risk claims.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any, Final

from pydantic import ValidationError

from evoloop.contracts.enums import RiskLevel, StrategyArm
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.patch import HarnessPatch, PatchOp


class PatchRejectedError(ValueError):
    """The patch is not admissible; the candidate must be recorded as ``invalid``."""


# Prefixes are JSON pointers; a path is allowed if it equals a prefix or lies beneath it (segment-wise).
ALLOWED_PATHS: Final[Mapping[StrategyArm, tuple[str, ...]]] = {
    StrategyArm.EPISODIC_RETRIEVAL: ("/retrieval/episodic",),
    StrategyArm.SEMANTIC_CONSOLIDATION: ("/retrieval/semantic", "/instructions/lessons"),
    # not /skills: the snapshot changes only when a skill passes its trial (ADR-027)
    StrategyArm.SKILL_EXTRACTION: ("/retrieval/procedural", "/tools/guidance/invoke_skill"),
    # System instructions are an approved evolution target (spec 9); they carry the agent's working rules,
    # so they belong to the planning-policy arm (MEDIUM risk, see RISK_RULES).
    StrategyArm.PLANNING_POLICY: ("/planning", "/instructions/system"),
    StrategyArm.TOOL_POLICY: ("/tools",),
    StrategyArm.WORKFLOW: ("/workflow",),
    StrategyArm.RETRIEVAL_POLICY: ("/retrieval",),
}

# Most specific rule wins; evaluated against every op. Anything not addressable at all is HIGH.
RISK_RULES: Final[tuple[tuple[str, RiskLevel], ...]] = (
    ("/tools/permissions", RiskLevel.HIGH),
    ("/tools/enabled", RiskLevel.HIGH),
    ("/instructions/system", RiskLevel.MEDIUM),
    ("/workflow", RiskLevel.MEDIUM),
    ("/skills", RiskLevel.MEDIUM),
)


def parse_pointer(path: str) -> list[str]:
    if not path.startswith("/"):
        raise PatchRejectedError(f"not a JSON pointer: {path!r}")
    return [seg.replace("~1", "/").replace("~0", "~") for seg in path[1:].split("/")]


def _under(path: str, prefix: str) -> bool:
    p, q = parse_pointer(path), parse_pointer(prefix)
    return p[: len(q)] == q


def is_addressable(path: str) -> bool:
    """True if some strategy arm may address this path at all."""
    return any(_under(path, prefix) for prefixes in ALLOWED_PATHS.values() for prefix in prefixes)


def classify_risk(patch: HarnessPatch) -> RiskLevel:
    level = RiskLevel.LOW
    for op in patch.ops:
        if not is_addressable(op.path):
            return RiskLevel.HIGH
        matches = [(len(parse_pointer(prefix)), risk) for prefix, risk in RISK_RULES if _under(op.path, prefix)]
        op_level = max(matches)[1] if matches else RiskLevel.LOW
        if op_level.rank > level.rank:
            level = op_level
    return level


def requires_human_approval(patch: HarnessPatch) -> bool:
    return classify_risk(patch) is RiskLevel.HIGH


def _apply_op(doc: Any, op: PatchOp) -> None:
    segments = parse_pointer(op.path)
    parent: Any = doc
    for seg in segments[:-1]:
        if isinstance(parent, dict) and seg in parent:
            parent = parent[seg]
        elif isinstance(parent, list) and seg.isdigit() and int(seg) < len(parent):
            parent = parent[int(seg)]
        else:
            raise PatchRejectedError(f"path does not exist: {op.path}")
    last = segments[-1]
    if isinstance(parent, dict):
        if op.op == "add":
            parent[last] = copy.deepcopy(op.value)
        elif last not in parent:
            raise PatchRejectedError(f"path does not exist: {op.path}")
        elif op.op == "replace":
            parent[last] = copy.deepcopy(op.value)
        else:
            del parent[last]
    elif isinstance(parent, list):
        if op.op == "add" and last == "-":
            parent.append(copy.deepcopy(op.value))
            return
        if not last.isdigit():
            raise PatchRejectedError(f"invalid list index in {op.path}")
        idx = int(last)
        if op.op == "add":
            if idx > len(parent):
                raise PatchRejectedError(f"list index out of range: {op.path}")
            parent.insert(idx, copy.deepcopy(op.value))
        elif idx >= len(parent):
            raise PatchRejectedError(f"list index out of range: {op.path}")
        elif op.op == "replace":
            parent[idx] = copy.deepcopy(op.value)
        else:
            parent.pop(idx)
    else:
        raise PatchRejectedError(f"cannot address into a scalar: {op.path}")


def apply_patch(bundle: HarnessBundle, patch: HarnessPatch, arm: StrategyArm) -> HarnessBundle:
    """Return the child bundle, or raise PatchRejectedError. The parent is never modified."""
    allowed = ALLOWED_PATHS[arm]
    for op in patch.ops:
        if not any(_under(op.path, prefix) for prefix in allowed):
            raise PatchRejectedError(f"path {op.path} is not allowed for strategy {arm.value}")
    doc = bundle.model_dump(mode="json")
    for op in patch.ops:
        _apply_op(doc, op)
    try:
        child = HarnessBundle.model_validate(doc)
    except ValidationError as exc:
        raise PatchRejectedError(f"patched bundle is invalid: {exc.error_count()} error(s)") from exc
    if child.content_hash() == bundle.content_hash():
        raise PatchRejectedError("patch is a no-op")
    return child
