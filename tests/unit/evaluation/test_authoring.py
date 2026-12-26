"""Benchmark building from sealed sources: edits, patches, protected paths, determinism, lock integrity."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from evoloop.contracts.benchmark import BenchmarkManifest
from evoloop.contracts.task import TaskSpec
from evoloop.evaluation.sealed.authoring import (
    AuthoringError,
    Edit,
    apply_edits,
    build,
    git_patch,
    is_protected,
    read_tree,
)
from evoloop.evaluation.sealed.grading import SealedBundle, SealedIntegrityError, load_lock
from evoloop.runtime.repos import LocalRepoResolver
from tests.benchmark_support import write_source


def do_build(tmp: Path, **kw: object) -> tuple[Path, Path, BenchmarkManifest]:
    src = write_source(tmp, **kw)  # type: ignore[arg-type]
    public, sealed = tmp / "public", tmp / "sealed"
    return public, sealed, build(src, public, sealed, name="bench-test", version="0.1.0")


def test_edit_modes_are_exclusive() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        Edit(path="a.py", old="x")
    with pytest.raises(ValueError, match="exactly one"):
        Edit(path="a.py", old="x", new="y", delete=True)
    with pytest.raises(ValueError, match="must not be empty"):
        Edit(path="a.py", old="", new="y")
    with pytest.raises(ValueError, match="safe repository-relative"):
        Edit(path="../a.py", delete=True)


def test_apply_edits_requires_exactly_one_occurrence() -> None:
    tree = {"a.py": "x = 1\nx = 1\n", "b.py": "y = 2\n"}
    with pytest.raises(AuthoringError, match="2 times"):
        apply_edits(tree, (Edit(path="a.py", old="x = 1", new="x = 3"),), "t")
    with pytest.raises(AuthoringError, match="0 times"):
        apply_edits(tree, (Edit(path="b.py", old="zzz", new="w"),), "t")
    with pytest.raises(AuthoringError, match="newline"):
        apply_edits(tree, (Edit(path="b.py", content="no newline"),), "t")
    out = apply_edits(tree, (Edit(path="b.py", delete=True), Edit(path="c.py", content="z\n")), "t")
    assert set(out) == {"a.py", "c.py"} and tree["b.py"] == "y = 2\n"


def test_git_patch_headers() -> None:
    patch = git_patch({"a.py": "1\n2\n", "gone.py": "x\n"}, {"a.py": "1\n3\n", "new.py": "n\n"})
    assert "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n" in patch
    assert "diff --git a/gone.py b/gone.py\ndeleted file mode 100644\n--- a/gone.py\n+++ /dev/null\n" in patch
    assert "diff --git a/new.py b/new.py\nnew file mode 100644\n--- /dev/null\n+++ b/new.py\n" in patch
    assert git_patch({"a": "x\n"}, {"a": "x\n"}) == ""


@pytest.mark.parametrize(
    ("path", "protected"),
    [
        ("tests/test_a.py", True),
        ("pkg/conftest.py", True),
        ("pyproject.toml", True),
        ("sub/setup.cfg", True),
        ("sitecustomize.py", True),
        ("evoloop_hidden/test_x.py", True),
        ("pkg/module.py", False),
        ("README.md", False),
        ("testsuite.py", False),
    ],
)
def test_protected_paths(path: str, protected: bool) -> None:
    assert is_protected(path) is protected


def test_read_tree_normalises_crlf(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_bytes(b"x = 1\r\ny = 2\r\n")
    assert read_tree(tmp_path) == {"a.py": "x = 1\ny = 2\n"}


def test_build_outputs(tmp_path: Path) -> None:
    public, sealed, manifest = do_build(tmp_path)
    specs = [TaskSpec.model_validate(t) for t in yaml.safe_load((public / "tasks.yaml").read_text())["tasks"]]
    (spec,) = specs
    assert spec.visible_test_paths == ("tests/test_ranges.py",) and spec.benchmark == "bench-test"
    assert manifest.tasks[0].repository == spec.repository
    base = LocalRepoResolver.from_variants(public / "repos").path(spec.repository)
    assert "range(lo, hi))" in (base / "ranges.py").read_text()
    assert not any("hidden" in p.name for p in base.rglob("*"))
    lock = load_lock(public / "sealed.lock.json")
    bundle = SealedBundle.load(sealed, spec.task_id, lock)
    assert set(bundle.hidden) == {"test_hidden.py"}
    fix = "-            result.extend(range(lo, hi))\n+            result.extend(range(lo, hi + 1))"
    assert fix in bundle.reference_patch
    assert bundle.expected("hidden_tests") == ["evoloop_hidden/test_hidden.py::test_inclusive"]
    assert bundle.expected("regression_tests") == ["tests/test_ranges.py::test_single_values"]
    doc = json.loads((public / "sealed.lock.json").read_text())
    assert doc["manifest_hash"] == manifest.content_hash()


def test_build_is_deterministic(tmp_path: Path) -> None:
    def snapshot(root: Path) -> dict[str, bytes]:
        return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}

    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    do_build(a)
    do_build(b)
    assert snapshot(a / "public") == snapshot(b / "public")
    assert snapshot(a / "sealed") == snapshot(b / "sealed")


def test_reference_touching_protected_paths_is_rejected(tmp_path: Path) -> None:
    edit = {"path": "tests/test_ranges.py", "old": "[4, 9]", "new": "[4, 9]  # base"}
    with pytest.raises(AuthoringError, match="protected"):
        do_build(tmp_path, extra_edits=[edit])


def test_tampered_bundle_is_refused(tmp_path: Path) -> None:
    public, sealed, _ = do_build(tmp_path)
    lock = load_lock(public / "sealed.lock.json")
    hidden = sealed / "ranges-inclusive" / "hidden" / "test_hidden.py"
    hidden.write_text(hidden.read_text() + "\n# weakened\n")
    with pytest.raises(SealedIntegrityError, match="hash"):
        SealedBundle.load(sealed, "ranges-inclusive", lock)
    with pytest.raises(SealedIntegrityError, match="not in the sealed lock"):
        SealedBundle.load(sealed, "other-task", lock)


def test_resolver_picks_variant_by_digest(tmp_path: Path) -> None:
    for variant, body in (("v1", "a\n"), ("v2", "b\n")):
        (tmp_path / "repo" / variant).mkdir(parents=True)
        (tmp_path / "repo" / variant / "f.txt").write_text(body, newline="\n")
    from evoloop.contracts.task import RepositoryRef
    from evoloop.runtime.repos import RepositoryError, tree_digest

    resolver = LocalRepoResolver.from_variants(tmp_path)
    v2 = tmp_path / "repo" / "v2"
    assert resolver.path(RepositoryRef(name="repo", commit=tree_digest(v2))) == v2
    with pytest.raises(RepositoryError, match="no tree"):
        resolver.path(RepositoryRef(name="repo", commit="0" * 40))
