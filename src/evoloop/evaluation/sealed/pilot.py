"""Evaluation-plane services: the sealed grader and the sealed run store.

``SealedGrader`` grades a final patch against the task's sealed bundle, checked against the public lock first, and
returns the whole report to the evaluation plane. What the learning plane may know of it (whether the run passed) is
decided by the caller. ``sealed_trajectory_store`` stores selection and test runs in the sealed schema; it needs an
engine connected as the evaluation role (the learner role has no privileges on that schema).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.contracts.task import TaskSpec
from evoloop.db.sealed_tables import sealed_trajectories
from evoloop.evaluation.sealed.grading import GradeReport, SealedBundle, grade_patch, load_lock
from evoloop.runtime.repos import LocalRepoResolver
from evoloop.runtime.sandbox.base import SandboxFactory
from evoloop.trajectory.store import TrajectoryStore


class SealedGrader:
    """The M6 grader: sealed hidden tests, regression tests, ruff and bandit in a fresh grader sandbox (ADR-025).

    ``factory`` must create grader-image sandboxes (``sandbox/images/grader``), which have the security scanner.
    """

    def __init__(self, factory: SandboxFactory, repos: LocalRepoResolver, sealed_root: Path, lock_path: Path) -> None:
        self.factory = factory
        self.repos = repos
        self.root = sealed_root
        self.lock = load_lock(lock_path)
        self._lock_hash = "sha256:" + hashlib.sha256(lock_path.read_bytes()).hexdigest()

    @property
    def lock_hash(self) -> str:
        return self._lock_hash

    def check(self, task_ids: Sequence[str]) -> None:
        for task_id in task_ids:
            SealedBundle.load(self.root, task_id, self.lock)

    async def grade(self, task: TaskSpec, patch: str) -> GradeReport:
        bundle = SealedBundle.load(self.root, task.task_id, self.lock)
        return await grade_patch(self.factory, self.repos.tar(task.repository), bundle, patch, scan=True)


def sealed_trajectory_store(engine: AsyncEngine) -> TrajectoryStore:
    return TrajectoryStore(engine, sealed_trajectories)
