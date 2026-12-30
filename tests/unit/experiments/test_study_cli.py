"""Study plans, splits with a selection part, and ``evoloop experiment`` without a database or a model."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from evoloop import cli
from evoloop.cli_experiment import committed_revision, make_plan, planned_runs
from evoloop.contracts.study import StudyPlan
from evoloop.experiments.catalog import load_yaml_contract
from evoloop.experiments.setup import ExperimentError, LearningSettings, PilotSplit
from tests import factories
from tests.study_support import study_config, study_split
from tests.unit.experiments.test_baselines_unit import PILOT, PILOT_CONFIGS, manifest

CONFIGS = [a for p in PILOT_CONFIGS for a in ("--config", str(p))]
SPLIT = ["--split", str(PILOT / "splits" / "m4-pilot.yaml"), "--public", str(PILOT)]


def main(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, dict[str, Any], str]:
    code = cli.main(["experiment", *argv])
    captured = capsys.readouterr()
    return code, json.loads(captured.out) if captured.out.strip() else {}, captured.err


def test_the_standard_plan_has_the_contrasts_its_arms_allow() -> None:
    split = study_split(study_config("B0").benchmark.manifest_hash)
    arms = [study_config(a, seed) for a in ("B0", "B2", "B3", "B4") for seed in (1, 2)]
    plan = make_plan("s", "confirmatory", arms, split)
    assert [c.contrast_id for c in plan.primary] == ["B4-B3", "B4-B2", "B4-B0", "B2-B0"] and plan.exploratory == ()
    assert plan.split_digest == split.digest() and len(plan.runs) == 8
    fewer = make_plan("s", "pilot", [study_config("B0"), study_config("B2")], split)
    assert [c.contrast_id for c in fewer.primary] == ["B2-B0"]
    data = study_config("B4").model_dump(mode="json") | {"baseline": "ablation", "name": "ab"}
    ablation = type(arms[0]).model_validate(data)
    with_ablation = make_plan("s", "pilot", [study_config("B4"), ablation], split, {"ab": "A1"})
    assert [(c.treatment, c.control) for c in with_ablation.exploratory] == [("A1", "B4")]
    for configs, labels in (([ablation], {}), ([study_config("B4")], {"b4-s3": "A1"})):
        with pytest.raises(ExperimentError, match="only an ablation"):
            make_plan("s", "pilot", configs, split, labels)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda p: p["runs"].append(p["runs"][0]), "names must be unique"),
        (lambda p: p["runs"].append(p["runs"][0] | {"name": "again"}), "one run per seed"),
        (lambda p: p["primary"].append(p["primary"][0]), "contrast ids"),
        (lambda p: p["primary"][0].update(control="B9"), "without runs"),
        (lambda p: p["primary"][0].update(control=p["primary"][0]["treatment"]), "different arms"),
    ],
)
def test_inconsistent_plans_are_invalid(change: Any, message: str) -> None:
    data = factories.all_examples()[StudyPlan].model_dump(mode="json")
    StudyPlan.model_validate(data)
    change(data)
    with pytest.raises(ValidationError, match=message):
        StudyPlan.model_validate(data)


def test_the_planned_runs_are_an_upper_bound_by_phase() -> None:
    split = study_split(study_config("B0").benchmark.manifest_hash)
    settings = LearningSettings()
    assert planned_runs(study_config("B0"), split, settings) == {"test": 4, "train": 0, "trial": 0, "select": 0}
    b4 = planned_runs(study_config("B4"), split, settings)
    # 3 checkpoints, 2 batches of 4, and per generation a screen of 3 and a confirmation of 4 pairs
    assert (b4["test"], b4["train"], b4["select"]) == (12, 8, 2 * (2 * 3 + 2 * 4)) and b4["trial"] > 0
    tight = study_config("B4", budget={"train_exposures": 6})
    assert planned_runs(tight, split, settings)["train"] == 6 and planned_runs(tight, split, settings)["trial"] == 0


def test_a_selection_part_must_be_disjoint_from_the_others(tmp_path: Path) -> None:
    text = "name: s\nmanifest_hash: '{}'\ntrain_repositories: [ledger]\nselection_repositories: [{}]\n"
    text += "test_repositories: [kvstore]\n"
    path = tmp_path / "split.yaml"
    path.write_text(text.format(manifest().content_hash(), "minicron"), encoding="utf-8")
    split = PilotSplit.load(path, manifest())
    repo = {t.task_id: t.repository.name for t in manifest().tasks}
    assert split.selection and {repo[t] for t in split.selection} == {"minicron"}
    for overlap in ("kvstore", "ledger"):
        path.write_text(text.format(manifest().content_hash(), overlap), encoding="utf-8")
        with pytest.raises(ExperimentError, match="overlap"):
            PilotSplit.load(path, manifest())


def test_a_plan_file_is_written_once(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    study = tmp_path / "study.yaml"
    plan_args = ["plan", "--name", "pilot-x", *CONFIGS, *SPLIT, "--out", str(study)]
    code, out, _ = main(capsys, *plan_args)
    assert code == 0 and out["runs"] == 3
    assert load_yaml_contract(study, StudyPlan).content_hash() == out["plan_hash"]
    code, _, err = main(capsys, *plan_args)
    assert code == 2 and "never overwritten" in err


def test_a_run_needs_a_committed_plan_and_a_clean_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def git(*argv: str) -> None:
        ident = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        subprocess.run(["git", *ident, *argv], cwd=tmp_path, check=True, capture_output=True)

    monkeypatch.chdir(tmp_path)
    study = Path("study.yaml")
    study.write_text("a\n", encoding="utf-8")
    git("init", "-q")
    with pytest.raises(ExperimentError, match="not committed"):
        committed_revision(study)
    git("add", ".")
    git("commit", "-qm", "plan")
    assert len(committed_revision(study)) == 40
    study.write_text("b\n", encoding="utf-8")
    with pytest.raises(ExperimentError, match="uncommitted changes"):
        committed_revision(study)


def test_errors_are_reported_without_a_traceback(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = main(capsys, "report", "--bundle", str(tmp_path), "--out", str(tmp_path / "out"))
    assert code == 2 and "not an export bundle" in err and "Traceback" not in err
    assert not (tmp_path / "out").exists()
