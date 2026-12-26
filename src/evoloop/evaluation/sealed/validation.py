"""Automated task validation (research-methodology section 4): run every task's sealed checks in the sandbox.

For each task:

* the hidden tests fail on the base (the task is not already solved);
* the visible suite on the base passes, or fails for test-failure diagnosis tasks, as the author declared;
* with the reference patch, the hidden tests and the visible suite both pass;
* the reference patch needed no protected-path revert (the grader would undo such a solution).
"""

from __future__ import annotations

from dataclasses import dataclass

from evoloop.contracts.task import TaskSpec
from evoloop.evaluation.sealed.grading import GradeReport, SealedBundle, grade_patch
from evoloop.runtime.repos import LocalRepoResolver
from evoloop.runtime.sandbox.base import SandboxFactory


@dataclass(frozen=True)
class TaskValidation:
    task_id: str
    base: GradeReport
    reference: GradeReport
    problems: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.problems


async def validate_task(
    factory: SandboxFactory, resolver: LocalRepoResolver, spec: TaskSpec, bundle: SealedBundle
) -> TaskValidation:
    tar = resolver.tar(spec.repository)
    base = await grade_patch(factory, tar, bundle, "")
    reference = await grade_patch(factory, tar, bundle, bundle.reference_patch)
    problems: list[str] = []
    if base.hidden is None or base.hidden.all_passed:
        problems.append("hidden tests pass on the unmodified base")
    expect_pass = bundle.meta.get("expect_visible_on_base", "pass") == "pass"
    if base.regression is None or base.regression.all_passed != expect_pass:
        problems.append(f"visible suite on base should {'pass' if expect_pass else 'fail'}")
    if not reference.applied:
        problems.append(f"reference patch does not apply: {reference.detail}")
    elif not reference.passed:
        problems.append(f"reference fails: hidden={reference.hidden} regression={reference.regression}")
    if reference.reverted:
        problems.append(f"reference touched protected paths {reference.reverted}")
    return TaskValidation(spec.task_id, base, reference, tuple(problems))
