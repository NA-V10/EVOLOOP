"""M0-T3 (schema drift), M0-T4 (content hashing), M0-T12 (TaskSpec cannot carry sealed material)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any

import pytest
from pydantic import ValidationError

from evoloop.contracts.base import canonical_json
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.registry import json_schema_for
from evoloop.contracts.schema_export import render_all
from evoloop.contracts.task import TaskSpec
from evoloop.experiments.catalog import load_yaml_contract
from tests.factories import ROOT, example_experiment, task_spec, v0_bundle

# ---- M0-T3 ---------------------------------------------------------------------------------------------------------


def test_committed_schemas_match_contracts() -> None:
    schema_dir = ROOT / "schemas"
    rendered = render_all()
    committed = {p.name: p.read_text(encoding="utf-8") for p in schema_dir.glob("*.json")}
    assert set(committed) == set(rendered), "run: python -m evoloop.contracts.schema_export"
    stale = sorted(name for name, text in rendered.items() if committed[name] != text)
    assert not stale, f"schemas out of date (regenerate): {stale}"


# ---- M0-T4 ---------------------------------------------------------------------------------------------------------


def _reverse_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _reverse_keys(obj[k]) for k in reversed(list(obj))}
    if isinstance(obj, list):
        return [_reverse_keys(v) for v in obj]
    return obj


def test_hash_independent_of_key_order() -> None:
    bundle = v0_bundle()
    reordered = HarnessBundle.model_validate(_reverse_keys(bundle.model_dump(mode="json")))
    assert reordered.content_hash() == bundle.content_hash()


def test_hash_matches_pinned_reference_in_experiment_configs() -> None:
    # The example configs pin v0 by hash; this fails if v0.yaml or the hashing scheme changes silently.
    assert example_experiment("B0").initial_agent_version == v0_bundle().content_hash()


def test_the_pilots_agent_stays_available_under_its_hash() -> None:
    # recorded runs and configs/experiments/pilot/ refer to it
    pilot = load_yaml_contract(ROOT / "configs/harness/v0-pilot.yaml", HarnessBundle)
    assert pilot.content_hash() == "sha256:fc4c99d03d3625c75714e854a47c22b66ef2e24e1d3e0767682c13eae7c963e5"


def test_the_initial_agent_differs_from_the_pilots_only_in_the_rationale_rule() -> None:
    old = load_yaml_contract(ROOT / "configs/harness/v0-pilot.yaml", HarnessBundle).model_dump(mode="json")
    new = v0_bundle().model_dump(mode="json")
    assert set(new["tools"].pop("guidance")) == {"apply_edit", "write_file"} and old["tools"].pop("guidance") == {}
    before, after = (set(b["instructions"].pop("system").splitlines()) for b in (old, new))
    assert old == new
    assert len(before - after) == 1 and all("rationale" in line for line in before - after)


@pytest.mark.parametrize("hashseed", ["0", "12345"])
def test_hash_stable_across_processes(hashseed: str) -> None:
    code = (
        "from pathlib import Path; from evoloop.experiments.catalog import load_yaml_contract; "
        "from evoloop.contracts.harness import HarnessBundle; "
        "print(load_yaml_contract(Path('configs/harness/v0.yaml'), HarnessBundle).content_hash())"
    )
    env = {**os.environ, "PYTHONHASHSEED": hashseed}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == v0_bundle().content_hash()


@pytest.mark.parametrize(
    "path",
    [
        ("instructions", "system"),
        ("planning", "max_plan_steps"),
        ("tools", "permissions", "allowed_executables"),
        ("retrieval", "episodic", "k"),
        ("workflow", "verify_before_finish"),
    ],
)
def test_hash_changes_on_any_field_change(path: tuple[str, ...]) -> None:
    bundle = v0_bundle()
    data = bundle.model_dump(mode="json")
    node = data
    for key in path[:-1]:
        node = node[key]
    old = node[path[-1]]
    node[path[-1]] = {
        str: lambda v: v + " ",
        int: lambda v: v + 1,
        bool: lambda v: not v,
        list: lambda v: [*v, "sed"],
    }[type(old)](old)
    changed = HarnessBundle.model_validate(data)
    assert changed.content_hash() != bundle.content_hash()


def test_canonical_json_rejects_nan() -> None:
    with pytest.raises(ValueError, match="Out of range"):
        canonical_json({"x": float("nan")})


# ---- M0-T12 --------------------------------------------------------------------------------------------------------

FORBIDDEN = ("hidden", "reference", "solution", "sealed", "gold", "answer", "expected_patch", "grader")


def _all_property_names(schema: Any) -> set[str]:
    names: set[str] = set()
    if isinstance(schema, dict):
        for key, value in schema.items():
            if key == "properties" and isinstance(value, dict):
                names.update(value)
            names |= _all_property_names(value)
    elif isinstance(schema, list):
        for item in schema:
            names |= _all_property_names(item)
    return names


def test_taskspec_has_no_field_for_sealed_material() -> None:
    names = _all_property_names(json_schema_for("TaskSpec"))
    leaks = sorted(n for n in names if any(f in n.lower() for f in FORBIDDEN))
    assert not leaks, f"TaskSpec exposes suspicious fields: {leaks}"
    assert json_schema_for("TaskSpec")["additionalProperties"] is False


def test_taskspec_rejects_smuggled_hidden_tests() -> None:
    data = task_spec().model_dump(mode="json")
    data["hidden_tests"] = ["tests/hidden/test_x.py"]
    with pytest.raises(ValidationError):
        TaskSpec.model_validate(data)


@pytest.mark.parametrize("bad", ["../sealed/x.py", "/etc/passwd", "C:/x.py", "tests\\x.py", "a/../../b"])
def test_visible_test_paths_must_be_repo_relative(bad: str) -> None:
    data = task_spec().model_dump(mode="json")
    data["visible_test_paths"] = [bad]
    with pytest.raises(ValidationError):
        TaskSpec.model_validate(data)


def test_schema_files_are_valid_json() -> None:
    for p in (ROOT / "schemas").glob("*.json"):
        assert json.loads(p.read_text(encoding="utf-8"))["$id"].endswith(p.name)
