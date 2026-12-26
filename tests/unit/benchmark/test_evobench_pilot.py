"""The committed EvoBench pilot files are consistent, and (when the private sealed source is present) rebuilding it
reproduces them byte for byte, so the committed specs cannot drift from the source the grader uses."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from evoloop.benchmark.splits import assign_splits
from evoloop.contracts.benchmark import BenchmarkManifest, SplitSpec
from evoloop.contracts.enums import Slice, Split
from evoloop.contracts.task import TaskSpec
from evoloop.evaluation.sealed.authoring import build
from evoloop.experiments.catalog import load_yaml_contract
from tests.factories import ROOT

PILOT = ROOT / "benchmarks" / "evobench-pilot"
SOURCE = ROOT / "benchmarks" / "sealed" / "evobench-pilot" / "source"


def specs() -> list[TaskSpec]:
    return [TaskSpec.model_validate(t) for t in yaml.safe_load((PILOT / "tasks.yaml").read_text("utf-8"))["tasks"]]


def test_specs_manifest_and_lock_agree() -> None:
    manifest = load_yaml_contract(PILOT / "manifest.yaml", BenchmarkManifest)
    lock = json.loads((PILOT / "sealed.lock.json").read_text("utf-8"))
    tasks = specs()
    assert len(tasks) == 12
    assert {t.task_id for t in tasks} == {t.task_id for t in manifest.tasks} == set(lock["bundles"])
    assert lock["manifest_hash"] == manifest.content_hash()
    by_id = {t.task_id: t for t in manifest.tasks}
    for t in tasks:
        assert t.benchmark == manifest.name == lock["benchmark"] == "evobench-pilot"
        assert by_id[t.task_id].repository == t.repository and by_id[t.task_id].family == t.family
        assert t.visible_test_paths and all(p.startswith("tests/") for p in t.visible_test_paths)
    assert {t.family for t in tasks} == {"bugfix", "feature", "testfix", "typefix", "refactor"}


def test_statements_do_not_leak_hidden_test_names() -> None:
    lock = json.loads((PILOT / "sealed.lock.json").read_text("utf-8"))
    text = (PILOT / "tasks.yaml").read_text("utf-8") + (PILOT / "README.md").read_text("utf-8")
    assert "evoloop_hidden" not in text and "test_hidden" not in text
    assert all(h.startswith("sha256:") for h in lock["bundles"].values())


def test_pilot_supports_a_family_heldout_split() -> None:
    manifest = load_yaml_contract(PILOT / "manifest.yaml", BenchmarkManifest)
    assignment = assign_splits(manifest, SplitSpec(seed=0, heldout_family="refactor"))
    heldout = [e for e in assignment.entries if e.slice is Slice.FAMILY_HELDOUT]
    assert [e.task_id for e in heldout] == ["minicron-extract-fields"]
    assert assignment.repo_splits["minicron"] is Split.TEST


@pytest.mark.skipif(not SOURCE.is_dir(), reason="private EvoBench pilot source not present")
def test_rebuild_reproduces_committed_files(tmp_path: Path) -> None:
    build(SOURCE, tmp_path / "public", tmp_path / "sealed", name="evobench-pilot", version="0.1.0")
    for name in ("tasks.yaml", "manifest.yaml", "sealed.lock.json"):
        assert (tmp_path / "public" / name).read_bytes() == (PILOT / name).read_bytes(), name
