"""Git-backed harness store (ADR-008, ADR-024).

A bare git repository (default ``var/harness-store``) holds every registered harness version as a commit whose tree
has ``harness.json`` (the canonical bundle) and, for candidates, ``candidate.json`` (patch and description):

* ``refs/versions/<sha256 hex>`` points at the first commit that stored that version;
* ``refs/heads/candidates/<candidate id>`` is the candidate's branch: its child bundle, committed on top of its
  parent version's commit, so ``git log`` on a branch is the candidate's lineage.

Commits are made with plumbing (``hash-object``, ``mktree``, ``commit-tree``, ``update-ref``): no working tree, no
checkout, no hooks. Author, committer and date are fixed, so the same content on the same parent gives the same
commit. The content hash stays the identity: :meth:`HarnessStore.read` re-validates the stored bundle and checks its
hash, so an edited store is detected, never trusted.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Final

from pydantic import ValidationError

from evoloop.contracts.harness import HarnessBundle

STORE_ENV: Final = "EVOLOOP_HARNESS_STORE"
DEFAULT_STORE: Final = Path("var/harness-store")
IDENTITY: Final = {
    "GIT_AUTHOR_NAME": "evoloop",
    "GIT_AUTHOR_EMAIL": "evoloop@localhost",
    "GIT_COMMITTER_NAME": "evoloop",
    "GIT_COMMITTER_EMAIL": "evoloop@localhost",
    "GIT_AUTHOR_DATE": "2026-01-01T00:00:00+0000",
    "GIT_COMMITTER_DATE": "2026-01-01T00:00:00+0000",
}
ZERO_OID: Final = "0" * 40
TIMEOUT_S: Final = 60


class HarnessStoreError(RuntimeError):
    pass


def bundle_json(bundle: HarnessBundle) -> str:
    return json.dumps(bundle.model_dump(mode="json"), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def version_ref(version_hash: str) -> str:
    return "refs/versions/" + version_hash.removeprefix("sha256:")


def candidate_branch(candidate_id: str) -> str:
    return f"refs/heads/candidates/{candidate_id}"


class HarnessStore:
    def __init__(self, root: Path | None = None, git: str = "git") -> None:
        self.root = root or Path(os.environ.get(STORE_ENV, str(DEFAULT_STORE)))
        self.git = git

    @classmethod
    def open(cls, root: Path | None = None) -> HarnessStore:
        store = cls(root)
        store.init()
        return store

    def init(self) -> None:
        if (self.root / "HEAD").is_file():
            return
        self.root.mkdir(parents=True, exist_ok=True)
        self._run("init", "--bare", "--quiet", git_dir=False, extra=(str(self.root),))

    # ------------------------------------------------------------------ git plumbing

    def _run(
        self,
        *args: str,
        stdin: str | None = None,
        git_dir: bool = True,
        extra: tuple[str, ...] = (),
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        """Run git with byte-exact I/O (text mode would turn newlines into CRLF on Windows)."""
        argv = [self.git, *((f"--git-dir={self.root}",) if git_dir else ()), *args, *extra]
        env = {**os.environ, **IDENTITY, "GIT_TERMINAL_PROMPT": "0"}
        try:
            done = subprocess.run(  # noqa: S603 - fixed argv; values are hashes and validated ids
                argv,
                input=None if stdin is None else stdin.encode("utf-8"),
                capture_output=True,
                env=env,
                timeout=TIMEOUT_S,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise HarnessStoreError(f"git failed: {exc}") from exc
        out = subprocess.CompletedProcess(
            argv, done.returncode, done.stdout.decode("utf-8", "replace"), done.stderr.decode("utf-8", "replace")
        )
        if check and out.returncode != 0:
            raise HarnessStoreError(f"git {args[0]} failed: {out.stderr.strip()[:500]}")
        return out

    def _blob(self, text: str) -> str:
        return self._run("hash-object", "-w", "--stdin", stdin=text).stdout.strip()

    def _resolve(self, ref: str) -> str | None:
        done = self._run("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", check=False)
        return done.stdout.strip() if done.returncode == 0 else None

    # ------------------------------------------------------------------ versions and candidates

    def commit_of(self, version_hash: str) -> str | None:
        return self._resolve(version_ref(version_hash))

    def commit_version(
        self,
        bundle: HarnessBundle,
        parent_hash: str | None = None,
        *,
        candidate_id: str | None = None,
        candidate: dict[str, Any] | None = None,
    ) -> str:
        """Store ``bundle`` on top of its parent's commit; with ``candidate_id``, on a new branch for it.

        Returns the commit. The parent must already be in the store. A candidate branch is created once and never
        moved; the version ref keeps the first commit of a version.
        """
        version_hash = bundle.content_hash()
        parent_commit = None
        if parent_hash is not None:
            parent_commit = self.commit_of(parent_hash)
            if parent_commit is None:
                raise HarnessStoreError(f"parent version {parent_hash} is not in the harness store")
        entries = [f"100644 blob {self._blob(bundle_json(bundle))}\tharness.json"]
        if candidate is not None:
            text = json.dumps(candidate, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
            entries.append(f"100644 blob {self._blob(text)}\tcandidate.json")
        tree = self._run("mktree", stdin="\n".join(sorted(entries, key=lambda e: e.split("\t")[1])) + "\n")
        message = f"{'candidate ' + candidate_id if candidate_id else 'version'}\n\nversion: {version_hash}\n"
        if parent_hash is not None:
            message += f"parent: {parent_hash}\n"
        parents = ("-p", parent_commit) if parent_commit else ()
        commit = self._run("commit-tree", tree.stdout.strip(), *parents, stdin=message).stdout.strip()
        if self.commit_of(version_hash) is None:
            self._run("update-ref", version_ref(version_hash), commit, ZERO_OID)
        if candidate_id is not None:
            branch = candidate_branch(candidate_id)
            done = self._run("check-ref-format", branch, check=False)
            if done.returncode != 0:
                raise HarnessStoreError(f"not a valid branch name for candidate {candidate_id!r}")
            if self._resolve(branch) is not None:
                raise HarnessStoreError(f"candidate {candidate_id} already has a branch")
            self._run("update-ref", branch, commit, ZERO_OID)
        return commit

    def read(self, commit: str, expected_hash: str | None = None) -> HarnessBundle:
        """The bundle stored at ``commit``, re-validated; with ``expected_hash``, it must have that content hash."""
        done = self._run("cat-file", "blob", f"{commit}:harness.json", check=False)
        if done.returncode != 0:
            raise HarnessStoreError(f"commit {commit} has no harness.json")
        try:
            bundle = HarnessBundle.model_validate(json.loads(done.stdout))
        except (ValueError, ValidationError) as exc:
            raise HarnessStoreError(f"harness.json at {commit} is not a valid bundle") from exc
        if expected_hash is not None and bundle.content_hash() != expected_hash:
            raise HarnessStoreError(f"harness.json at {commit} has hash {bundle.content_hash()}, not {expected_hash}")
        return bundle

    def branch(self, candidate_id: str) -> str | None:
        return self._resolve(candidate_branch(candidate_id))

    def history(self, commit: str) -> list[str]:
        """Version hashes from ``commit`` back to the root (newest first)."""
        done = self._run("log", "--format=%B%x00", commit)
        out = []
        for message in done.stdout.split("\0"):
            for line in message.splitlines():
                if line.startswith("version: "):
                    out.append(line.removeprefix("version: ").strip())
        return out
