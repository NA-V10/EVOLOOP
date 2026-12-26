"""M2 exit criteria, end to end through the CLI:

* a run produces a complete trajectory with all required fields (stored in Postgres, artifacts registered);
* a ReplayProvider re-run of the stored trajectory reproduces an identical event sequence;
* migrations go up and down through ``evoloop db``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evoloop.cli import main
from evoloop.contracts.enums import RunOutcome, RunPurpose, Workload
from evoloop.contracts.trajectory import Trajectory
from evoloop.db.settings import DbSettings
from evoloop.trajectory.artifacts import LocalArtifactStore
from evoloop.trajectory.store import event_artifact_refs
from tests.docker_support import requires_docker
from tests.factories import ROOT
from tests.pg_support import requires_postgres

MODEL = str(ROOT / "configs" / "models" / "fake-coder.yaml")
TOY = ["--tasks", str(ROOT / "benchmarks/toy/tasks.yaml"), "--repos", str(ROOT / "benchmarks/toy/repos")]


def use_db(monkeypatch: pytest.MonkeyPatch, settings: DbSettings, artifacts: Path) -> None:
    for key, value in {
        "EVOLOOP_PG_HOST": settings.host,
        "EVOLOOP_PG_PORT": str(settings.port),
        "EVOLOOP_PG_DB": settings.database,
        "EVOLOOP_PG_USER": settings.user,
        "EVOLOOP_PG_PASSWORD": settings.password.get_secret_value(),
        "EVOLOOP_ARTIFACT_ROOT": str(artifacts),
    }.items():
        monkeypatch.setenv(key, value)


def cli(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, dict[str, object]]:
    code = main(list(argv))
    out = capsys.readouterr().out
    return code, (json.loads(out) if out.strip() else {})


@pytest.mark.parametrize("_", [None], ids=["db"])
@requires_postgres[0]
@requires_postgres[1]
def test_db_commands_migrate_up_and_down(
    _: None, pg_empty: DbSettings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_db(monkeypatch, pg_empty, tmp_path)
    assert cli(capsys, "db", "current")[1]["revision"] is None
    code, out = cli(capsys, "db", "upgrade")
    assert code == 0 and out["revision"] == out["head"]
    assert main(["db", "downgrade"]) == 2
    assert "--yes" in capsys.readouterr().err
    assert cli(capsys, "db", "downgrade", "--yes")[1]["revision"] is None
    assert cli(capsys, "db", "upgrade")[1]["revision"] == out["head"]
    # Without the password the commands fail cleanly and print nothing secret.
    monkeypatch.delenv("EVOLOOP_PG_PASSWORD")
    assert main(["db", "current"]) == 2
    assert "EVOLOOP_PG_PASSWORD is not set" in capsys.readouterr().err


@requires_docker[0]
@requires_docker[1]
@requires_postgres[0]
@requires_postgres[1]
def test_stored_run_is_complete_and_replays_identically(
    pg_db: DbSettings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    artifacts = tmp_path / "artifacts"
    use_db(monkeypatch, pg_db, artifacts)
    code, run = cli(
        capsys,
        "run-task", "--task", "toy-ranges", *TOY, "--model", MODEL, "--db", "--db-role", "owner",
        "--fake-script", str(ROOT / "configs/fake-scripts/toy-ranges.yaml"), "--out", str(tmp_path / "runs"),
    )  # fmt: skip
    assert code == 0 and run["outcome"] == "finished"
    stored_info = run["stored"]
    assert isinstance(stored_info, dict)
    tid = str(stored_info["trajectory_id"])

    code, shown = cli(capsys, "trajectories", "show", tid, "--db-role", "owner")
    assert code == 0
    traj = Trajectory.model_validate(shown["trajectory"])

    # Complete: every header field a finished pilot run must have.
    assert traj.purpose is RunPurpose.PILOT and traj.outcome is RunOutcome.FINISHED
    assert set(traj.model_config_hashes) == {Workload.CODER}
    assert traj.sandbox_image_id is not None and traj.sandbox_image_id.startswith("sha256:")
    assert traj.ended_at is not None and traj.ended_at >= traj.started_at
    assert traj.visible_tests is not None and traj.visible_tests.all_passed
    assert traj.final_patch_ref is not None and traj.recording_ref is not None
    assert traj.usage.prompt_tokens > 0 and traj.wall_ms > 0 and traj.sandbox_ms > 0
    assert traj.started_at == traj.events[0].ts
    assert traj.events[0].type == "task_received" and traj.events[-1].type == "task_completed"
    # The JSON file written alongside is exactly the stored trajectory.
    on_disk = Trajectory.model_validate_json(Path(str(run["trajectory"])).read_text(encoding="utf-8"))
    differing = {k for k, v in on_disk.model_dump().items() if traj.model_dump()[k] != v}
    assert differing == set()
    # Every artifact the trajectory refers to exists and matches its hash.
    blobs = LocalArtifactStore(artifacts)
    refs = {traj.final_patch_ref, traj.recording_ref} | {r for e in traj.events for r in event_artifact_refs(e)}
    for ref in refs:
        assert ref is not None
        blobs.get(ref)  # raises if missing or corrupted

    code, listed = cli(capsys, "trajectories", "list", "--purpose", "pilot", "--db-role", "owner")
    assert code == 0 and [r["trajectory_id"] for r in listed["trajectories"]] == [tid]  # type: ignore[union-attr, index]
    assert cli(capsys, "trajectories", "list", "--purpose", "train", "--db-role", "owner")[1]["trajectories"] == []

    code, replayed = cli(capsys, "replay", tid, *TOY, "--out", str(tmp_path / "runs"), "--db-role", "owner")
    assert replayed["identical"] is True, replayed
    assert replayed["recording_remaining"] == 0 and code == 0
    assert replayed["original_events"] == len(traj.events)
