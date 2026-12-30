"""The committed files of the harder EvoBench batch are consistent, its split keeps repositories apart, and (when the
private sealed source is present) rebuilding it reproduces them byte for byte."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from evoloop.contracts.benchmark import BenchmarkManifest
from evoloop.contracts.task import TaskSpec
from evoloop.evaluation.sealed.authoring import build
from evoloop.experiments.catalog import load_yaml_contract
from evoloop.experiments.setup import PilotSplit
from tests.factories import ROOT

BENCH = ROOT / "benchmarks" / "evobench-hard"
SOURCE = ROOT / "benchmarks" / "sealed" / "evobench-hard" / "source"
PILOT_REPOSITORIES = {"ledger", "minicron", "kvstore"}


def manifest() -> BenchmarkManifest:
    return load_yaml_contract(BENCH / "manifest.yaml", BenchmarkManifest)


def test_specs_manifest_and_lock_agree() -> None:
    lock = json.loads((BENCH / "sealed.lock.json").read_text("utf-8"))
    raw = yaml.safe_load((BENCH / "tasks.yaml").read_text("utf-8"))["tasks"]
    specs = {t.task_id: t for t in map(TaskSpec.model_validate, raw)}
    tasks = {t.task_id: t for t in manifest().tasks}
    assert len(raw) == 20
    assert set(specs) == set(tasks) == set(lock["bundles"])
    assert lock["manifest_hash"] == manifest().content_hash()
    for task_id, spec in specs.items():
        assert spec.benchmark == lock["benchmark"] == "evobench-hard"
        assert (tasks[task_id].repository, tasks[task_id].family) == (spec.repository, spec.family)
    assert not PILOT_REPOSITORIES & {t.repository.name for t in tasks.values()}


def test_public_files_do_not_mention_hidden_tests() -> None:
    for path in BENCH.glob("*.*"):
        text = path.read_text("utf-8")
        assert "evoloop_hidden" not in text and "test_hidden" not in text, path.name


def test_split_covers_every_task_and_holds_families_out() -> None:
    split = PilotSplit.load(BENCH / "splits" / "draft.yaml", manifest())
    parts = [split.train, split.trial, split.selection, split.test]
    assert [len(p) for p in parts] == [6, 2, 4, 8]
    assert sorted(t for p in parts for t in p) == sorted(t.task_id for t in manifest().tasks)
    family = {t.task_id: t.family for t in manifest().tasks}
    learned_from = {family[t] for t in (*split.train, *split.trial)}
    assert {"refactor", "typefix"} <= {family[t] for t in split.test} - learned_from


@pytest.mark.skipif(not SOURCE.is_dir(), reason="private source of the harder EvoBench batch not present")
def test_rebuild_reproduces_committed_files(tmp_path: Path) -> None:
    build(SOURCE, tmp_path / "public", tmp_path / "sealed", name="evobench-hard", version="0.1.0")
    for name in ("tasks.yaml", "manifest.yaml", "sealed.lock.json"):
        assert (tmp_path / "public" / name).read_bytes() == (BENCH / name).read_bytes(), name
