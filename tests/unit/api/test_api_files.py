"""The parts of the API that need no database: settings, files, the OpenAPI document and the command's refusals."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evoloop.api import files
from evoloop.api.queries import changes
from evoloop.api.settings import ApiConfigError, ApiSettings
from evoloop.cli import main
from evoloop.cli_api import openapi_text
from tests.factories import ROOT


@pytest.mark.parametrize("token", [None, "", "short", "x" * 31])
def test_a_missing_or_short_token_is_refused(token: str | None) -> None:
    with pytest.raises(ApiConfigError, match="EVOLOOP_API_TOKEN"):
        ApiSettings.from_env(Path("x"), {} if token is None else {"EVOLOOP_API_TOKEN": token})


def test_the_token_is_not_in_the_settings_repr() -> None:
    settings = ApiSettings.from_env(Path("x"), {"EVOLOOP_API_TOKEN": "s3cret" * 8})
    assert "s3cret" not in repr(settings)


def test_the_committed_openapi_document_is_current() -> None:
    """The dashboard's types are generated from it: ``evoloop api schema``, then ``npm run types`` in dashboard/."""
    assert (ROOT / "dashboard" / "openapi.json").read_text(encoding="utf-8") == openapi_text()


def test_the_document_offers_no_way_to_hidden_material() -> None:
    text = openapi_text()
    assert "evidence_ref" not in text and "hidden_test_command" not in text and "reference_patch" not in text
    writes = [p for p, item in json.loads(text)["paths"].items() if set(item) - {"get"}]
    assert writes == ["/api/evolution/candidates/{candidate_id}/decision"]


def test_benchmarks_and_tasks_come_from_the_public_files() -> None:
    found = {b.name: b for b in files.benchmarks(ROOT / "benchmarks")}
    assert set(found) == {"evobench-hard", "evobench-medium", "evobench-pilot"}
    hard = found["evobench-hard"]
    assert (
        hard.pinned
        and hard.tasks == 20
        and hard.splits == {"draft": {"train": 6, "trial": 2, "selection": 4, "test": 8}}
    )
    assert not found["evobench-pilot"].pinned
    assert len(files.tasks(ROOT / "benchmarks")) == 52


def test_a_split_made_for_another_version_is_left_out(tmp_path: Path) -> None:
    folder = tmp_path / "bench"
    (folder / "splits").mkdir(parents=True)
    source = ROOT / "benchmarks" / "evobench-hard"
    (folder / "manifest.yaml").write_bytes((source / "manifest.yaml").read_bytes())
    split = (source / "splits" / "draft.yaml").read_text(encoding="utf-8")
    (folder / "splits" / "draft.yaml").write_text(split.replace("fffbbf74", "00000000"), encoding="utf-8")
    assert files.benchmarks(tmp_path)[0].splits == {}


def test_only_study_reports_are_read(tmp_path: Path) -> None:
    good = {"format": "study-report/1", "plan_hash": "sha256:" + "1" * 64}
    for name, text in (
        ("a", "not json"),
        ("b", json.dumps({"format": "other"})),
        ("c", json.dumps(good)),
        ("d", "[1]"),
    ):
        (tmp_path / name).mkdir()
        (tmp_path / name / "report.json").write_text(text, encoding="utf-8")
    assert {r.file for r in files.reports(tmp_path).values()} == {"c/report.json"}


def test_changes_name_the_leaves_that_differ() -> None:
    before = {"a": {"x": 1, "y": [1]}, "gone": 0, "same": "s"}
    after = {"a": {"x": 2, "y": [1]}, "new": None, "same": "s"}
    assert [c.model_dump() for c in changes(before, after)] == [
        {"path": "/a/x", "before": 1, "after": 2},
        {"path": "/gone", "before": 0, "after": None},
        {"path": "/new", "before": None, "after": None},
    ]


def test_the_server_refuses_to_listen_beyond_the_machine(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["api", "serve", "--host", "0.0.0.0"]) == 2  # noqa: S104 - it must be refused
    assert "loopback" in capsys.readouterr().err
