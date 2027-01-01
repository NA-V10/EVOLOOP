"""The committed files of the two EvoBench batches are consistent, their splits keep repositories apart, and (when the
private sealed source is present) rebuilding gives the same files byte for byte."""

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

BATCHES = ("evobench-hard", "evobench-medium")
PILOT_REPOSITORIES = {"ledger", "minicron", "kvstore"}


def manifest(name: str) -> BenchmarkManifest:
    return load_yaml_contract(ROOT / "benchmarks" / name / "manifest.yaml", BenchmarkManifest)


@pytest.mark.parametrize("name", BATCHES)
def test_specs_manifest_and_lock_agree(name: str) -> None:
    bench = ROOT / "benchmarks" / name
    lock = json.loads((bench / "sealed.lock.json").read_text("utf-8"))
    raw = yaml.safe_load((bench / "tasks.yaml").read_text("utf-8"))["tasks"]
    specs = {t.task_id: t for t in map(TaskSpec.model_validate, raw)}
    tasks = {t.task_id: t for t in manifest(name).tasks}
    assert len(raw) == 20
    assert set(specs) == set(tasks) == set(lock["bundles"])
    assert lock["manifest_hash"] == manifest(name).content_hash()
    for task_id, spec in specs.items():
        assert spec.benchmark == lock["benchmark"] == name
        assert (tasks[task_id].repository, tasks[task_id].family) == (spec.repository, spec.family)


def test_batches_share_no_repository() -> None:
    seen = set(PILOT_REPOSITORIES)
    for name in BATCHES:
        repositories = {t.repository.name for t in manifest(name).tasks}
        assert len(repositories) == 5 and not seen & repositories
        seen |= repositories


@pytest.mark.parametrize("name", BATCHES)
def test_public_files_do_not_mention_hidden_tests(name: str) -> None:
    for path in (ROOT / "benchmarks" / name).glob("*.*"):
        text = path.read_text("utf-8")
        assert "evoloop_hidden" not in text and "test_hidden" not in text, path.name


@pytest.mark.parametrize("name", BATCHES)
def test_split_covers_every_task_and_holds_families_out(name: str) -> None:
    split = PilotSplit.load(ROOT / "benchmarks" / name / "splits" / "draft.yaml", manifest(name))
    parts = [split.train, split.trial, split.selection, split.test]
    assert [len(p) for p in parts] == [6, 2, 4, 8]
    assert sorted(t for p in parts for t in p) == sorted(t.task_id for t in manifest(name).tasks)
    family = {t.task_id: t.family for t in manifest(name).tasks}
    learned_from = {family[t] for t in (*split.train, *split.trial)}
    assert {"refactor", "typefix"} <= {family[t] for t in split.test} - learned_from


@pytest.mark.parametrize("name", BATCHES)
def test_rebuild_reproduces_committed_files(name: str, tmp_path: Path) -> None:
    source = ROOT / "benchmarks" / "sealed" / name / "source"
    if not source.is_dir():
        pytest.skip(f"private source of {name} not present")
    build(source, tmp_path / "public", tmp_path / "sealed", name=name, version=manifest(name).version)
    for file in ("tasks.yaml", "manifest.yaml", "sealed.lock.json"):
        assert (tmp_path / "public" / file).read_bytes() == (ROOT / "benchmarks" / name / file).read_bytes(), file
