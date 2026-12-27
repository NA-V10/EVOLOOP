"""The git-backed harness store: one branch per candidate on top of its parent's commit, verified on read."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from evoloop.contracts.enums import StrategyArm
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.patch import HarnessPatch, PatchOp
from evoloop.evolution.harness_store import HarnessStore, HarnessStoreError, candidate_branch
from evoloop.evolution.patching import apply_patch
from tests import factories


def child(steps: int) -> HarnessBundle:
    patch = HarnessPatch(ops=(PatchOp(op="replace", path="/planning/max_plan_steps", value=steps),))
    return apply_patch(factories.v0_bundle(), patch, StrategyArm.PLANNING_POLICY)


def git(store: Path, *args: str, stdin: str | None = None) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "x", "GIT_AUTHOR_EMAIL": "x@x", "GIT_COMMITTER_NAME": "x"}
    env["GIT_COMMITTER_EMAIL"] = "x@x"
    data = None if stdin is None else stdin.encode()  # bytes: text mode writes CRLF on Windows
    done = subprocess.run(["git", f"--git-dir={store}", *args], input=data, capture_output=True, check=True, env=env)
    return done.stdout.decode().strip()


def test_versions_and_candidate_branches(tmp_path: Path) -> None:
    store = HarnessStore.open(tmp_path / "store")
    v0, c1 = factories.v0_bundle(), child(5)
    root = store.commit_version(v0)
    assert store.commit_of(v0.content_hash()) == root
    commit = store.commit_version(c1, v0.content_hash(), candidate_id="cand-1", candidate={"note": "x"})
    assert store.branch("cand-1") == commit
    assert store.read(commit, c1.content_hash()) == c1
    assert store.history(commit) == [c1.content_hash(), v0.content_hash()]  # the branch is the lineage
    assert "candidate.json" in git(tmp_path / "store", "ls-tree", "--name-only", commit)
    with pytest.raises(HarnessStoreError, match="already has a branch"):
        store.commit_version(c1, v0.content_hash(), candidate_id="cand-1")
    with pytest.raises(HarnessStoreError, match="hash"):
        store.read(commit, v0.content_hash())
    assert store.commit_version(v0) == root  # same content, same parent: same commit
    assert HarnessStore.open(tmp_path / "store").branch("cand-1") == commit


def test_parents_must_be_stored_and_branch_names_must_be_safe(tmp_path: Path) -> None:
    store = HarnessStore.open(tmp_path / "store")
    v0 = factories.v0_bundle()
    with pytest.raises(HarnessStoreError, match="not in the harness store"):
        store.commit_version(v0, "sha256:" + "1" * 64)
    store.commit_version(v0)
    for bad in ("../escape", "a..b", "x y", "x~1", "x:y"):
        with pytest.raises(HarnessStoreError):
            store.commit_version(child(4), v0.content_hash(), candidate_id=bad)


def test_a_tampered_store_is_detected(tmp_path: Path) -> None:
    root = tmp_path / "store"
    store = HarnessStore.open(root)
    store.commit_version(factories.v0_bundle())
    blob = git(root, "hash-object", "-w", "--stdin", stdin='{"not": "a bundle"}')
    tree = git(root, "mktree", stdin=f"100644 blob {blob}\tharness.json\n")
    fake = git(root, "commit-tree", tree, "-m", "evil")
    git(root, "update-ref", candidate_branch("evil"), fake)
    with pytest.raises(HarnessStoreError, match="not a valid bundle"):
        store.read(fake)
