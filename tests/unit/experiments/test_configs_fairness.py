"""M0-T10: experiment configs validate, resolve their hash references, and pass/fail fairness correctly."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from evoloop.contracts.enums import Baseline
from evoloop.contracts.experiment import ExperimentConfig
from evoloop.experiments.catalog import ConfigCatalog
from evoloop.experiments.fairness import FairnessViolationError, check_fairness, fairness_violations
from tests.factories import CONFIGS, DUMMY_MANIFEST, example_experiment

BASELINES = ["B0", "B1", "B2", "B3", "B4"]


def variant(cfg: ExperimentConfig, **updates: Any) -> ExperimentConfig:
    data = cfg.model_dump(mode="json")
    for dotted, value in updates.items():
        node = data
        *parents, leaf = dotted.split("__")
        for p in parents:
            node = node[p]
        node[leaf] = value
    return ExperimentConfig.model_validate(data)


def test_example_configs_resolve_against_catalog() -> None:
    catalog = ConfigCatalog.load(CONFIGS, [DUMMY_MANIFEST])
    for b in BASELINES:
        assert catalog.unresolved(example_experiment(b)) == [], b


def test_b0_to_b4_are_fair() -> None:
    check_fairness([example_experiment(b) for b in BASELINES])


@pytest.mark.parametrize(
    ("field", "value", "expected_path"),
    [
        ("limits__max_steps", 41, "limits.max_steps"),
        ("models__coder", "sha256:" + "0" * 64, "models.coder"),
        ("budget__learning_usd", 151.0, "budget.learning_usd"),
        ("schedule__train_batch", 49, "schedule.train_batch"),
        ("promotion__delta_min", 0.05, "promotion.delta_min"),
        ("initial_agent_version", "sha256:" + "1" * 64, "initial_agent_version"),
    ],
)
def test_difference_outside_learning_is_a_named_violation(field: str, value: Any, expected_path: str) -> None:
    configs = [example_experiment("B3"), variant(example_experiment("B4"), **{field: value})]
    with pytest.raises(FairnessViolationError) as exc:
        check_fairness(configs)
    assert any(f"'{expected_path}'" in v for v in exc.value.violations), exc.value.violations


def test_learning_block_may_differ() -> None:
    b4_ucb = variant(
        example_experiment("B4"),
        name="b4-ucb",
        learning__selector={"algorithm": "lin_ucb", "feature_spec": "repo-v1", "ucb_alpha": 1.0},
    )
    check_fairness([example_experiment("B3"), example_experiment("B4"), b4_ucb])


def test_seed_sets_must_match_across_baselines() -> None:
    b4_seed2 = variant(example_experiment("B4"), name="b4-seed2", seed=2)
    violations = fairness_violations([example_experiment("B0"), example_experiment("B4"), b4_seed2])
    assert any("same seed set" in v for v in violations)


def test_duplicate_names_rejected() -> None:
    assert "experiment names must be unique" in fairness_violations([example_experiment("B0")] * 2)


@pytest.mark.parametrize(
    ("baseline", "learning"),
    [
        ("B0", {"reflection": True, "memory": False, "consolidation": False, "evolution": False}),
        ("B2", {"reflection": True, "memory": True, "consolidation": False, "evolution": False}),
        (
            "B3",
            {
                "reflection": True,
                "memory": True,
                "consolidation": True,
                "evolution": True,
                "selector": {"algorithm": "lin_ts"},
                "reward": {},
            },
        ),
        (
            "B4",
            {
                "reflection": True,
                "memory": True,
                "consolidation": True,
                "evolution": True,
                "selector": {"algorithm": "uniform"},
                "reward": {},
            },
        ),
        ("B4", {"reflection": True, "memory": True, "consolidation": True, "evolution": True}),
    ],
)
def test_baseline_learning_mismatch_rejected(baseline: str, learning: dict[str, Any]) -> None:
    data = example_experiment("B0").model_dump(mode="json")
    data["baseline"] = baseline
    data["learning"] = learning
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(data)


def test_every_workload_must_be_bound() -> None:
    data = example_experiment("B0").model_dump(mode="json")
    del data["models"]["meta_worker"]
    with pytest.raises(ValidationError, match="missing"):
        ExperimentConfig.model_validate(data)


def test_ablation_baseline_allows_custom_learning() -> None:
    cfg = variant(
        example_experiment("B4"),
        name="a1-noncontextual",
        baseline=Baseline.ABLATION.value,
        learning__selector={"algorithm": "non_contextual_ts"},
    )
    check_fairness([example_experiment("B4"), cfg])


def test_catalog_detects_wrong_workload_binding() -> None:
    catalog = ConfigCatalog.load(CONFIGS, [DUMMY_MANIFEST])
    cfg = example_experiment("B0")
    swapped = variant(cfg, models__coder=cfg.models[next(w for w in cfg.models if w.value == "analyzer")])
    assert any("is for analyzer, bound to coder" in p for p in catalog.unresolved(swapped))
