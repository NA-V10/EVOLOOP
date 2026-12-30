"""``evoloop experiment`` from the pre-registration to the report, on the pilot benchmark's configurations. Only what
costs money or needs a container is scripted: the models, the sandboxes and the grader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from evoloop import cli, cli_experiment
from evoloop.contracts.model import ModelConfig
from evoloop.contracts.task import TaskSpec
from evoloop.db.engine import make_engine
from evoloop.db.settings import EVAL_ROLE, LEARNER_ROLE, DbSettings
from evoloop.evaluation.sealed.grading import GradeReport
from evoloop.runtime.providers.errors import ProviderError
from tests import factories
from tests.db_samples import memory_store
from tests.fakes import FakeSandboxFactory
from tests.integration.test_db_cli import use_db
from tests.pg_support import requires_postgres
from tests.runtime_support import toy_resolver, toy_tasks
from tests.study_support import ScriptedCoder, ScriptedExtractor, ScriptedGrader

pytestmark = requires_postgres
PILOT = factories.ROOT / "benchmarks" / "evobench-pilot"
CONFIGS = [a for i in range(3) for a in ("--config", str(factories.CONFIGS / f"experiments/pilot/b{i}.yaml"))]
WHERE = ["--split", str(PILOT / "splits/m4-pilot.yaml"), "--public", str(PILOT)]


class Boxes(FakeSandboxFactory):
    def __init__(self, spec: Any) -> None:
        super().__init__(toy_tasks()["toy-ranges"].visible_test_command)
        self.image = spec.image

    async def image_id(self) -> str:
        return f"id-of-{self.image}"


class Repos:
    @staticmethod
    def from_variants(_: Path) -> Any:
        class Toy:
            def tar(self, _: Any) -> bytes:
                return toy_resolver().tar(toy_tasks()["toy-ranges"].repository)

        return Toy()


class Grader(ScriptedGrader):
    """Passes exactly the runs that used the skill."""

    def __init__(self, *_: Any) -> None:
        super().__init__()

    async def grade(self, task: TaskSpec, patch: str) -> GradeReport:
        number = 0 if "skilled" in patch else 3
        return await super().grade(task.model_copy(update={"task_id": f"x-{number}"}), patch)


def test_plan_run_export_and_report(
    pg_db: DbSettings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_db(monkeypatch, pg_db, tmp_path / "blobs")
    roles = {"learner": LEARNER_ROLE, "eval": EVAL_ROLE}
    monkeypatch.setattr(cli_experiment, "engine_for", lambda who: make_engine(pg_db, assume_role=roles[who]))
    monkeypatch.setattr(cli_experiment, "DockerSandboxFactory", Boxes)
    monkeypatch.setattr(cli_experiment, "LocalRepoResolver", Repos)
    monkeypatch.setattr(cli_experiment, "SealedGrader", Grader)
    monkeypatch.setattr(cli_experiment, "MemoryStore", lambda engine, *_: memory_store(engine))
    monkeypatch.setattr(cli_experiment, "committed_revision", lambda _: "c" * 40)
    monkeypatch.setenv("EVOLOOP_HARNESS_STORE", str(tmp_path / "store"))
    down = {"now": True}

    def provider(config: ModelConfig, _: str | None) -> tuple[Any, tuple[str, ...]]:
        inner: Any = ScriptedCoder(config) if config.workload.value == "coder" else ScriptedExtractor()

        class Provider:
            async def complete(self, request: Any) -> Any:
                if down["now"]:
                    raise ProviderError("503")
                return await inner.complete(request)

        return Provider(), ("key-that-is-redacted",)

    monkeypatch.setattr(cli_experiment, "_provider", provider)
    study, ledger = tmp_path / "study.yaml", tmp_path / "ledger.jsonl"

    def main(*argv: str) -> tuple[int, dict[str, Any], str]:
        code = cli.main(["experiment", *argv])
        captured = capsys.readouterr()
        return code, json.loads(captured.out) if captured.out.strip() else {}, captured.err

    assert main("plan", "--name", "pilot", *CONFIGS, *WHERE, "--out", str(study))[0] == 0
    run = ["run", "--study", str(study), *CONFIGS, *WHERE, "--configs", str(factories.CONFIGS),
           "--ledger", str(ledger), "--budget-usd", "1.0"]  # fmt: skip
    code, plan, _ = main(*run, "--dry-run")
    assert code == 0 and plan["total_runs_at_most"] == 36 and not ledger.exists()

    code, _, err = main(*run)
    assert code == 2 and "nothing is lost" in err and "503" in err and "Traceback" not in err
    down["now"] = False
    code, done, err = main(*run)
    assert code == 0, err
    ids = ["pilot.m4-pilot-b0", "pilot.m4-pilot-b1", "pilot.m4-pilot-b2"]
    assert sorted(done["completed"]) == ids and done["spent_usd"] > 0
    assert done["spent_usd"] + done["budget_remaining_usd"] == pytest.approx(1.0)

    exports = tmp_path / "exports"
    code, out, err = main("export", *[a for i in ids for a in ("--experiment", i)], "--out", str(exports), *WHERE)
    assert code == 0, err
    bundles = [a for b in out["bundles"].values() for a in ("--bundle", b["path"])]
    code, out, err = main("report", *bundles, "--out", str(tmp_path / "report"))
    assert code == 0 and out["missing_runs"] == [], err
    doc = json.loads((tmp_path / "report" / "report.json").read_text(encoding="utf-8"))
    (contrast,) = doc["contrasts"]
    assert contrast["contrast_id"] == "B2-B0" and contrast["delta_P"]["estimate"] == 1.0
    assert "| B2-B0 | primary | +100.0 pp" in (tmp_path / "report" / "report.md").read_text(encoding="utf-8")
    manifest = json.loads((exports / ids[2] / "manifest.json").read_text(encoding="utf-8"))
    environment = manifest["experiment"]["environment"]
    assert environment["code_commit"] == "c" * 40 and environment["grader_image_id"] == "id-of-evoloop/grader-sandbox:1"
    assert environment["model_ids"]["coder"] == "gpt-6-luna"
