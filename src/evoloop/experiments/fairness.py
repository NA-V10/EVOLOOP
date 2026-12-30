"""Fairness invariants across compared configurations (methodology section 3.2, M0-T10)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any, Final

from evoloop.contracts.enums import Baseline
from evoloop.contracts.experiment import ExperimentConfig

PERMITTED_TO_DIFFER: Final = frozenset({"name", "baseline", "seed", "learning"})


class FairnessViolationError(ValueError):
    def __init__(self, violations: Sequence[str]) -> None:
        self.violations = tuple(violations)
        super().__init__("fairness violations:\n  " + "\n  ".join(self.violations))


def _diff_paths(a: Any, b: Any, prefix: str) -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out: list[str] = []
        for key in sorted(set(a) | set(b), key=str):
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in a or key not in b:
                out.append(path)
            else:
                out.extend(_diff_paths(a[key], b[key], path))
        return out
    return [] if a == b else [prefix]


def fairness_violations(configs: Sequence[ExperimentConfig]) -> list[str]:
    violations: list[str] = []
    names = [c.name for c in configs]
    if len(set(names)) != len(names):
        violations.append("experiment names must be unique")
    if len(configs) < 2:
        return violations
    reference = configs[0]
    ref_dump = {k: v for k, v in reference.model_dump(mode="json").items() if k not in PERMITTED_TO_DIFFER}
    for cfg in configs[1:]:
        dump = {k: v for k, v in cfg.model_dump(mode="json").items() if k not in PERMITTED_TO_DIFFER}
        violations.extend(
            f"{cfg.name} differs from {reference.name} in '{path}'" for path in _diff_paths(ref_dump, dump, "")
        )
    seeds: dict[Baseline, set[int]] = defaultdict(set)
    for cfg in configs:
        if cfg.baseline is not Baseline.ABLATION:  # ablations may run fewer seeds, disclosed (methodology section 8)
            seeds[cfg.baseline].add(cfg.seed)
    seed_sets = {frozenset(s) for s in seeds.values()}
    if len(seed_sets) > 1:
        detail = ", ".join(f"{b.value}={sorted(s)}" for b, s in sorted(seeds.items()))
        violations.append(f"every baseline must use the same seed set ({detail})")
    return violations


def check_fairness(configs: Sequence[ExperimentConfig]) -> None:
    """Raise FairnessViolationError unless the configurations differ only where permitted."""
    violations = fairness_violations(configs)
    if violations:
        raise FairnessViolationError(violations)
