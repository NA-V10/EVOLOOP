"""The parts of the reproducibility package that need no study (M10, ADR-032)."""

from __future__ import annotations

import subprocess
import tarfile
from io import BytesIO
from pathlib import Path

import pytest

from evoloop.cli_experiment import source_archive
from evoloop.experiments.audit import difference
from evoloop.experiments.setup import ExperimentError
from evoloop.runtime.redaction import Redactor


@pytest.mark.parametrize(
    ("a", "b", "where"),
    [
        ({"a": [1, 0.1 + 0.2]}, {"a": [1, 0.3]}, None),  # rounding in the last digit
        ({"a": [1, 0.3]}, {"a": [1, 0.3001]}, "/a/1"),
        ({"a": 1}, {"a": 1, "b": None}, "keys differ"),
        ([1], [1, 2], "1 items, not 2"),
        (True, 1, "/"),
        (None, 0, "/"),
        ("x", "y", "/"),
        (1, 1.0, None),
        (float("inf"), 1.0, "/"),
    ],
)
def test_documents_are_equal_up_to_rounding_only(a: object, b: object, where: str | None) -> None:
    found = difference(a, b)
    assert found is None if where is None else found is not None and where in found


def test_only_real_secret_values_block_the_source() -> None:
    redactor = Redactor(("correct-horse-battery",))
    assert redactor.holds_known_secret(b"x = 'correct-horse-battery'")
    assert not redactor.holds_known_secret(b"KEY = 'sk-test-key-not-real-1234567890'")  # a made-up key in a test


def test_the_source_archive_is_the_commit_with_unix_line_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def git(*argv: str) -> None:
        identity = ("-c", "user.name=t", "-c", "user.email=t@example.invalid")
        subprocess.run(["git", *identity, *argv], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    git("config", "core.autocrlf", "true")
    (tmp_path / "a.py").write_bytes(b"x = 1\ny = 2\n")
    (tmp_path / ".gitignore").write_bytes(b".env\n")
    (tmp_path / ".env").write_bytes(b"KEY=value\n")
    git("add", "-A")
    git("commit", "-m", "one")
    monkeypatch.chdir(tmp_path)
    data, commit = source_archive()
    with tarfile.open(fileobj=BytesIO(data)) as tar:
        assert sorted(tar.getnames()) == [".gitignore", "a.py"]
        member = tar.extractfile("a.py")
        assert member is not None and member.read() == b"x = 1\ny = 2\n"
    assert len(commit) == 40 and source_archive() == (data, commit)
    (tmp_path / "a.py").write_bytes(b"x = 3\n")
    with pytest.raises(ExperimentError, match="uncommitted changes"):
        source_archive()
