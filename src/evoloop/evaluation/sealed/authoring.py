"""Build a benchmark from its sealed source (EvoBench pilot; ADR-018).

Source layout (sealed, never committed)::

    source/upstream/<repo>/...            the repository in its *solved* state, with its visible tests
    source/tasks/<task_id>/task.yaml      TaskSource: public statement plus the edits that create the task's base
    source/tasks/<task_id>/hidden/*.py    hidden tests

Each task's base tree is the upstream repository with that task's edits applied. Its reference patch is the git
diff from base back to upstream. Outputs:

* public (committed): ``tasks.yaml`` (TaskSpecs), ``manifest.yaml`` (BenchmarkManifest) and ``sealed.lock.json``
  (sha256 of every sealed bundle). Also, *not* committed, ``repos/<repo>/<task_id>/``: the base trees the agent
  receives. Each tree alone is public to the agent, but together the trees of one repository reveal each other's
  solutions.
* sealed: ``<task_id>/hidden/...`` and ``<task_id>/reference.patch``, read only by the grader.

Building is deterministic: the same source gives byte-identical outputs.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import Field, model_validator

from evoloop.benchmark.identity import spec_digest
from evoloop.contracts.base import Contract
from evoloop.contracts.benchmark import BenchmarkManifest, BenchmarkTask
from evoloop.contracts.ids import Identifier
from evoloop.contracts.task import RelPath, RepositoryRef, TaskSpec
from evoloop.runtime.repos import EXCLUDED_DIRS, tree_digest

VISIBLE_TEST_COMMAND = ("python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests")
PROTECTED_NAMES = frozenset(
    {
        "conftest.py",
        "pytest.ini",
        "tox.ini",
        "setup.cfg",
        "pyproject.toml",
        "mypy.ini",
        ".mypy.ini",
        "ruff.toml",
        ".ruff.toml",
        "sitecustomize.py",
        "usercustomize.py",
    }
)
"""Test and tool configuration. The grader reverts agent changes to these, wherever they are."""
PROTECTED_PREFIXES = ("tests/",)
HIDDEN_DIR = "evoloop_hidden"
PYTEST_INI = "[pytest]\npythonpath = ..\naddopts = --import-mode=importlib\n"
"""Grader-owned pytest config, written to ``evoloop_hidden/pytest.ini``; ini paths are relative to that directory."""


class AuthoringError(ValueError):
    pass


def is_protected(path: str) -> bool:
    return (
        path.startswith(PROTECTED_PREFIXES)
        or path.rsplit("/", 1)[-1] in PROTECTED_NAMES
        or (path == HIDDEN_DIR or path.startswith(HIDDEN_DIR + "/"))
    )


class Edit(Contract):
    path: RelPath
    old: str | None = None
    new: str | None = None
    content: str | None = None
    delete: bool = False

    @model_validator(mode="after")
    def _one_mode(self) -> Self:
        modes = [self.old is not None, self.content is not None, self.delete]
        if sum(modes) != 1 or (self.old is not None) != (self.new is not None):
            raise ValueError("an edit is exactly one of: old+new, content, delete")
        if self.old == "":
            raise ValueError("old must not be empty")
        return self


class TaskSource(Contract):
    task_id: Identifier
    repo: Identifier
    family: Identifier
    difficulty: Literal["easy", "medium", "hard"]
    tags: tuple[Identifier, ...] = ()
    statement_md: str = Field(min_length=1, max_length=20_000)
    expect_visible_on_base: Literal["pass", "fail"]
    """Whether the visible suite passes on the base (``fail`` only for test-failure diagnosis tasks)."""
    edits: tuple[Edit, ...] = Field(min_length=1)


Tree = dict[str, str]


def read_tree(root: Path) -> Tree:
    """All files under ``root`` as text with LF line endings (sources may be checked out with CRLF)."""
    if not root.is_dir():
        raise AuthoringError(f"not a directory: {root}")
    tree: Tree = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(part in EXCLUDED_DIRS for part in rel.parts) or path.suffix == ".pyc" or not path.is_file():
            continue
        if path.is_symlink():
            raise AuthoringError(f"symlink in source: {path}")
        try:
            text = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AuthoringError(f"not UTF-8 text: {path}") from exc
        tree[rel.as_posix()] = text.replace("\r\n", "\n")
    return tree


def apply_edits(tree: Tree, edits: tuple[Edit, ...], task_id: str) -> Tree:
    out = dict(tree)
    for i, edit in enumerate(edits):
        where = f"{task_id} edit {i} ({edit.path})"
        if edit.delete:
            if edit.path not in out:
                raise AuthoringError(f"{where}: cannot delete a missing file")
            del out[edit.path]
        elif edit.content is not None:
            out[edit.path] = edit.content
        elif edit.old is not None and edit.new is not None:
            text = out.get(edit.path)
            if text is None:
                raise AuthoringError(f"{where}: file does not exist")
            count = text.count(edit.old)
            if count != 1:
                raise AuthoringError(f"{where}: old text occurs {count} times, expected exactly once")
            out[edit.path] = text.replace(edit.old, edit.new, 1)
    for path, text in out.items():
        if text and not text.endswith("\n"):
            raise AuthoringError(f"{task_id}: {path} does not end with a newline")
    return out


def git_patch(base: Tree, target: Tree) -> str:
    """A ``git apply``-compatible unified diff turning ``base`` into ``target`` (text files, LF, final newline)."""
    chunks: list[str] = []
    for path in sorted(set(base) | set(target)):
        a, b = base.get(path), target.get(path)
        if a == b:
            continue
        head = [f"diff --git a/{path} b/{path}\n"]
        if a is None:
            head.append("new file mode 100644\n")
        elif b is None:
            head.append("deleted file mode 100644\n")
        body = difflib.unified_diff(
            (a or "").splitlines(keepends=True),
            (b or "").splitlines(keepends=True),
            fromfile="/dev/null" if a is None else f"a/{path}",
            tofile="/dev/null" if b is None else f"b/{path}",
        )
        chunks.append("".join(head) + "".join(body))
    return "".join(chunks)


def tree_sha256(files: dict[str, bytes]) -> str:
    h = hashlib.sha256()
    for rel in sorted(files):
        data = files[rel]
        h.update(f"{rel}\0{len(data)}\0".encode())
        h.update(data)
    return f"sha256:{h.hexdigest()}"


def bundle_files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _write_tree(root: Path, tree: Tree) -> None:
    if root.exists():
        shutil.rmtree(root)
    for rel, text in tree.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))


def _dump_yaml(data: object, comment: str) -> str:
    body = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=120, default_flow_style=False)
    return f"# {comment}\n{body}"


def collect_test_names(tree: Tree, target: str, hidden: Tree | None = None) -> list[str]:
    """Test ids (``file::name``) that pytest collects for ``target`` in ``tree``, with the grader's settings.

    Runs pytest on the host over the task author's own code (never agent code). The grader later requires the
    executed tests to be exactly these, so code under test cannot fake a pass by printing a summary and exiting.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        files = dict(tree)
        files[f"{HIDDEN_DIR}/pytest.ini"] = PYTEST_INI
        for rel, text in (hidden or {}).items():
            files[f"{HIDDEN_DIR}/{rel}"] = text
        _write_tree(root / "w", files)
        res = subprocess.run(  # noqa: S603 - fixed argv, author-written code only
            [
                sys.executable, "-P", "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                "--noconftest", "-c", f"{HIDDEN_DIR}/pytest.ini", "--rootdir", ".", target,
            ],
            cwd=root / "w",
            capture_output=True,
            text=True,
            timeout=300,
            env={"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PATH": "", "SYSTEMROOT": os.environ.get("SYSTEMROOT", "")},
        )  # fmt: skip
    ids = sorted(line.strip() for line in res.stdout.splitlines() if "::" in line)
    if res.returncode != 0 or not ids:
        raise AuthoringError(
            f"collecting {target} failed (exit {res.returncode}): {res.stdout[-1500:]}{res.stderr[-500:]}"
        )
    return ids


def load_sources(source: Path) -> tuple[dict[str, Tree], list[tuple[TaskSource, Tree]]]:
    upstream = {p.name: read_tree(p) for p in sorted((source / "upstream").iterdir()) if p.is_dir()}
    tasks: list[tuple[TaskSource, Tree]] = []
    for task_dir in sorted((source / "tasks").iterdir()):
        if not task_dir.is_dir():
            continue
        raw = yaml.safe_load((task_dir / "task.yaml").read_text(encoding="utf-8"))
        spec = TaskSource.model_validate(raw)
        if spec.task_id != task_dir.name:
            raise AuthoringError(f"task directory {task_dir.name} holds task_id {spec.task_id}")
        if spec.repo not in upstream:
            raise AuthoringError(f"{spec.task_id}: unknown repo {spec.repo}")
        hidden = read_tree(task_dir / "hidden")
        if not any(p.rsplit("/", 1)[-1].startswith("test_") for p in hidden):
            raise AuthoringError(f"{spec.task_id}: no hidden test files")
        tasks.append((spec, hidden))
    if not tasks:
        raise AuthoringError("no tasks in source")
    return upstream, tasks


UNPINNED = frozenset({("evobench-pilot", "0.1.0")})
"""Built before manifests pinned specs and bundles. Recorded runs refer to its hash, so it stays as it was (ADR-028)."""


def build(source: Path, public: Path, sealed: Path, *, name: str, version: str) -> BenchmarkManifest:
    upstream, tasks = load_sources(source)
    specs: list[TaskSpec] = []
    entries: list[BenchmarkTask] = []
    lock: dict[str, str] = {}
    if sealed.exists():
        shutil.rmtree(sealed)
    for src, hidden in tasks:
        base = apply_edits(upstream[src.repo], src.edits, src.task_id)
        patch = git_patch(base, upstream[src.repo])
        if not patch:
            raise AuthoringError(f"{src.task_id}: edits do not change the repository")
        touched = sorted({p for p in set(base) | set(upstream[src.repo]) if base.get(p) != upstream[src.repo].get(p)})
        if bad := [p for p in touched if is_protected(p)]:
            raise AuthoringError(f"{src.task_id}: the reference solution touches grader-protected paths {bad}")
        if HIDDEN_DIR in {p.split("/", 1)[0] for p in base}:
            raise AuthoringError(f"{src.task_id}: base tree uses the reserved directory {HIDDEN_DIR}")
        tree_dir = public / "repos" / src.repo / src.task_id
        _write_tree(tree_dir, base)
        commit = tree_digest(tree_dir)
        visible = tuple(sorted(p for p in base if p.startswith("tests/")))
        if not visible:
            raise AuthoringError(f"{src.task_id}: base tree has no visible tests")
        ref = RepositoryRef(name=src.repo, commit=commit)
        specs.append(
            TaskSpec(
                task_id=src.task_id,
                benchmark=name,
                benchmark_version=version,
                repository=ref,
                family=src.family,
                statement_md=src.statement_md,
                visible_test_command=VISIBLE_TEST_COMMAND,
                visible_test_paths=visible,
                tags=src.tags,
            )
        )
        bundle = sealed / src.task_id
        _write_tree(bundle / "hidden", hidden)
        (bundle / "reference.patch").write_bytes(patch.encode("utf-8"))
        meta = {
            "expect_visible_on_base": src.expect_visible_on_base,
            "hidden_tests": collect_test_names(upstream[src.repo], HIDDEN_DIR, hidden),
            "regression_tests": collect_test_names(base, "tests"),
        }
        (bundle / "meta.json").write_bytes((json.dumps(meta, sort_keys=True) + "\n").encode())
        lock[src.task_id] = tree_sha256(bundle_files(bundle))
        pinned = (name, version) not in UNPINNED
        entries.append(
            BenchmarkTask(
                task_id=src.task_id,
                repository=ref,
                family=src.family,
                difficulty=src.difficulty,
                tags=src.tags,
                spec_sha256=spec_digest(specs[-1]) if pinned else None,
                bundle_sha256=lock[src.task_id] if pinned else None,
            )
        )
    manifest = BenchmarkManifest(name=name, version=version, tasks=tuple(entries))
    public.mkdir(parents=True, exist_ok=True)
    (public / "tasks.yaml").write_bytes(
        _dump_yaml(
            {"tasks": [s.model_dump(mode="json", exclude_defaults=True) for s in specs]},
            f"{name} {version} task specs. GENERATED by `evoloop bench-build` from the sealed source; do not edit.",
        ).encode("utf-8")
    )
    (public / "manifest.yaml").write_bytes(
        _dump_yaml(
            manifest.model_dump(mode="json", exclude_defaults=True),
            f"{name} {version} manifest. GENERATED; content hash {manifest.content_hash()}",
        ).encode("utf-8")
    )
    lock_doc = {"benchmark": name, "version": version, "manifest_hash": manifest.content_hash(), "bundles": lock}
    (public / "sealed.lock.json").write_bytes((json.dumps(lock_doc, indent=2, sort_keys=True) + "\n").encode())
    return manifest
