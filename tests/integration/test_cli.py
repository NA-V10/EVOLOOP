"""`evoloop run-task`: argument errors fail fast (no Docker needed); a scripted run writes a valid pilot trajectory."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evoloop.cli import main
from evoloop.contracts.enums import RunOutcome, RunPurpose
from evoloop.contracts.trajectory import Trajectory
from tests.docker_support import docker_unavailable_reason
from tests.factories import ROOT

MODEL = str(ROOT / "configs" / "models" / "fake-coder.yaml")
EXAMPLE = str(ROOT / "configs" / "models" / "examples" / "openai-compatible-coder.example.yaml")
COMMON = ["--tasks", str(ROOT / "benchmarks/toy/tasks.yaml"), "--repos", str(ROOT / "benchmarks/toy/repos")]


def test_missing_api_key_env_fails_fast(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EVOLOOP_TEST_MISSING_KEY", raising=False)
    code = main(
        ["run-task", "--task", "toy-ranges", *COMMON, "--model", EXAMPLE, "--api-key-env", "EVOLOOP_TEST_MISSING_KEY"]
    )
    assert code == 2 and "EVOLOOP_TEST_MISSING_KEY is not set" in capsys.readouterr().err


def test_unknown_task_and_missing_script(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run-task", "--task", "nope", *COMMON, "--model", MODEL]) == 2
    assert main(["run-task", "--task", "toy-ranges", *COMMON, "--model", MODEL]) == 2
    err = capsys.readouterr().err
    assert "not found" in err and "--fake-script" in err


@pytest.mark.docker
@pytest.mark.skipif(docker_unavailable_reason() is not None, reason=docker_unavailable_reason() or "")
def test_scripted_run_writes_a_pilot_trajectory(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "run-task", "--task", "toy-ranges", *COMMON, "--model", MODEL,
            "--fake-script", str(ROOT / "configs/fake-scripts/toy-ranges.yaml"),
            "--hidden-check", str(ROOT / "benchmarks/toy/checks/ranges_check.py"),
            "--record", str(tmp_path / "rec.jsonl"), "--out", str(tmp_path / "runs"),
        ]
    )  # fmt: skip
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["outcome"] == "finished" and summary["hidden_check_passed"] is True
    traj = Trajectory.model_validate_json(Path(summary["trajectory"]).read_text(encoding="utf-8"))
    assert traj.purpose is RunPurpose.PILOT and traj.outcome is RunOutcome.FINISHED
    assert traj.final_patch_ref is not None
    assert (tmp_path / "rec.jsonl").read_text(encoding="utf-8").count("\n") == 6
