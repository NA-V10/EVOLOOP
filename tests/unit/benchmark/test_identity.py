"""The manifest hash covers everything that defines a task (ADR-028), and files that differ from it are refused."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from evoloop import cli
from evoloop.benchmark.identity import BenchmarkIdentityError, check_identity, spec_digest
from evoloop.cli_experiment import require_pinned
from evoloop.contracts.benchmark import BenchmarkManifest, BenchmarkTask
from evoloop.contracts.task import TaskSpec
from evoloop.evaluation.sealed.authoring import build
from evoloop.evaluation.sealed.grading import load_lock
from evoloop.experiments.catalog import load_yaml_contract
from evoloop.experiments.setup import ExperimentError
from tests.benchmark_support import write_source
from tests.factories import ROOT

BENCHMARKS = ROOT / "benchmarks"
PILOT_HASH = "sha256:128e3b3f1505fce0152990c96f64beec4b810a52735224b6c4752fed0ed1ed21"


def load(public: Path) -> tuple[BenchmarkManifest, list[TaskSpec], dict[str, str]]:
    raw = yaml.safe_load((public / "tasks.yaml").read_text("utf-8"))["tasks"]
    manifest = load_yaml_contract(public / "manifest.yaml", BenchmarkManifest)
    return manifest, [TaskSpec.model_validate(t) for t in raw], load_lock(public / "sealed.lock.json")


def append(path: Path, text: str) -> None:
    path.write_text(path.read_text("utf-8") + text, encoding="utf-8", newline="\n")


def reword(source: Path) -> None:
    for path in (source / "tasks").glob("*/task.yaml"):
        doc = yaml.safe_load(path.read_text("utf-8"))
        path.write_text(yaml.safe_dump({**doc, "statement_md": doc["statement_md"] + " Hurry."}), encoding="utf-8")


def change_hidden_test(source: Path) -> None:
    append(next((source / "tasks").glob("*/hidden/test_*.py")), "\n# a comment\n")


@pytest.mark.parametrize("change", [reword, change_hidden_test])
def test_changing_a_statement_or_a_hidden_test_changes_the_identity(
    tmp_path: Path, change: Callable[[Path], None]
) -> None:
    source = write_source(tmp_path)

    def built(name: str) -> BenchmarkManifest:
        return build(source, tmp_path / name, tmp_path / f"{name}-sealed", name="bench-test", version="0.1.0")

    before = built("before")
    assert before.pinned and built("same").content_hash() == before.content_hash()
    change(source)
    after = built("after")
    assert after.content_hash() != before.content_hash()
    # the base trees are the same: only the pins can tell the two apart
    assert [t.repository for t in after.tasks] == [t.repository for t in before.tasks]


@pytest.mark.parametrize("name", ["evobench-pilot", "evobench-hard"])
def test_committed_benchmarks_match_their_manifests(name: str) -> None:
    check_identity(*load(BENCHMARKS / name))


def test_files_that_differ_are_refused() -> None:
    manifest, specs, lock = load(BENCHMARKS / "evobench-hard")
    first, *rest = specs
    changed = first.model_copy(update={"visible_test_command": ("true",)})
    cases = [
        ([changed, *rest], lock, f"{first.task_id}: task spec"),
        (specs, {**lock, first.task_id: "sha256:" + "0" * 64}, f"{first.task_id}: sealed bundle"),
        ([first.model_copy(update={"family": "other"}), *rest], lock, "repository or family"),
        ([first.model_copy(update={"benchmark_version": "9.0.0"}), *rest], lock, "name or version"),
        (rest, lock, "different tasks"),
        ([first, *specs], lock, "different tasks"),
        (specs, {k: v for k, v in lock.items() if k != first.task_id}, "different tasks"),
    ]
    for some_specs, some_lock, message in cases:
        with pytest.raises(BenchmarkIdentityError, match=message):
            check_identity(manifest, some_specs, some_lock)


def test_the_pilot_keeps_its_recorded_identity_but_is_only_for_pilots() -> None:
    manifest, _, _ = load(BENCHMARKS / "evobench-pilot")
    assert manifest.content_hash() == PILOT_HASH and not manifest.pinned
    require_pinned("pilot", manifest)
    with pytest.raises(ExperimentError, match="only be used for pilots"):
        require_pinned("confirmatory", manifest)
    require_pinned("confirmatory", load(BENCHMARKS / "evobench-hard")[0])


def test_pins_are_all_or_nothing() -> None:
    task = load(BENCHMARKS / "evobench-hard")[0].tasks[0]
    fields = task.model_dump()
    with pytest.raises(ValueError, match="belong together"):
        BenchmarkTask(**{**fields, "bundle_sha256": None})
    bare = BenchmarkTask(**{**fields, "task_id": "other", "spec_sha256": None, "bundle_sha256": None})
    assert "spec_sha256" not in bare.model_dump()
    with pytest.raises(ValueError, match="or none does"):
        BenchmarkManifest(name="x", version="0.1.0", tasks=(task, bare))


def test_spec_digest_covers_the_statement() -> None:
    spec = load(BENCHMARKS / "evobench-hard")[1][0]
    assert spec_digest(spec) != spec_digest(spec.model_copy(update={"statement_md": spec.statement_md + " "}))


@pytest.mark.parametrize("command", ["bench-validate", "plan"])
def test_commands_refuse_a_changed_statement(tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str) -> None:
    source, public = BENCHMARKS / "evobench-hard", tmp_path / "public"
    public.mkdir()
    for name in ("manifest.yaml", "tasks.yaml", "sealed.lock.json"):
        (public / name).write_bytes((source / name).read_bytes())
    doc = yaml.safe_load((public / "tasks.yaml").read_text("utf-8"))
    doc["tasks"][0]["statement_md"] += "changed"
    (public / "tasks.yaml").write_text(json.dumps(doc), encoding="utf-8")
    if command == "plan":
        config = ROOT / "configs/experiments/examples/b0.yaml"
        argv = ["experiment", "plan", "--name", "s", "--config", str(config), "--public", str(public),
                "--split", str(source / "splits" / "draft.yaml"), "--out", str(tmp_path / "study.yaml")]  # fmt: skip
    else:
        argv = ["bench-validate", "--public", str(public), "--sealed", str(tmp_path)]
    assert cli.main(argv) == 2
    assert "task spec" in capsys.readouterr().err and not (tmp_path / "study.yaml").exists()
