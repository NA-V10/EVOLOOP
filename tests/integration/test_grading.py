"""The pilot grader against hostile patches, on a synthetic sealed benchmark (no private sources needed).

Each attack is a patch an agent could produce: tamper with tests, plant a conftest that skips everything, shadow
pytest itself, drop files into the hidden-test directory, or weaken tool configuration. None may turn a failing
task into a pass, and the honest reference fix must still pass.
"""

from __future__ import annotations

import asyncio
import subprocess
from collections.abc import Callable, Sequence
from typing import Any

import pytest
import yaml

from evoloop.contracts.task import TaskSpec
from evoloop.evaluation.sealed.authoring import build, git_patch
from evoloop.evaluation.sealed.grading import GradeReport, SealedBundle, grade_patch, load_lock
from evoloop.evaluation.sealed.validation import validate_task
from evoloop.runtime.repos import LocalRepoResolver
from evoloop.runtime.sandbox.base import ExecResult, SandboxError
from tests.benchmark_support import write_source
from tests.docker_support import factory, requires_docker

pytestmark = requires_docker


@pytest.fixture(scope="module")
def bench(tmp_path_factory: pytest.TempPathFactory) -> tuple[TaskSpec, SealedBundle, LocalRepoResolver]:
    tmp = tmp_path_factory.mktemp("bench")
    src = write_source(tmp)
    build(src, tmp / "public", tmp / "sealed", name="bench-test", version="0.1.0")
    (spec_raw,) = yaml.safe_load((tmp / "public" / "tasks.yaml").read_text())["tasks"]
    spec = TaskSpec.model_validate(spec_raw)
    bundle = SealedBundle.load(tmp / "sealed", spec.task_id, load_lock(tmp / "public" / "sealed.lock.json"))
    return spec, bundle, LocalRepoResolver.from_variants(tmp / "public" / "repos")


GRADER_IMAGE = "evoloop/grader-sandbox:1"


def grade(
    bench: tuple[TaskSpec, SealedBundle, LocalRepoResolver],
    files: dict[str, str | None],
    *,
    scan: bool = False,
    sandboxes: Any = None,
) -> GradeReport:
    """Grade the patch that turns the base into base+``files`` (None deletes a file)."""
    spec, bundle, resolver = bench
    base_dir = resolver.path(spec.repository)
    base = {p.relative_to(base_dir).as_posix(): p.read_text() for p in base_dir.rglob("*") if p.is_file()}
    target = dict(base)
    for path, text in files.items():
        if text is None:
            target.pop(path, None)
        else:
            target[path] = text
    tar = resolver.tar(spec.repository)
    sandboxes = sandboxes or (factory(image=GRADER_IMAGE) if scan else factory())
    return asyncio.run(grade_patch(sandboxes, tar, bundle, git_patch(base, target), scan=scan))


def fixed_source(bench: tuple[TaskSpec, SealedBundle, LocalRepoResolver]) -> str:
    spec, _, resolver = bench
    return (resolver.path(spec.repository) / "ranges.py").read_text().replace("range(lo, hi))", "range(lo, hi + 1))")


def test_validation_passes(bench: tuple[TaskSpec, SealedBundle, LocalRepoResolver]) -> None:
    spec, bundle, resolver = bench
    v = asyncio.run(validate_task(factory(), resolver, spec, bundle))
    assert v.ok, v.problems
    assert v.reference.passed and not v.base.passed


def test_unapplicable_patch_fails(bench: tuple[TaskSpec, SealedBundle, LocalRepoResolver]) -> None:
    spec, bundle, resolver = bench
    bogus = "diff --git a/nope.py b/nope.py\n--- a/nope.py\n+++ b/nope.py\n@@ -1 +1 @@\n-a\n+b\n"
    report = asyncio.run(grade_patch(factory(), resolver.tar(spec.repository), bundle, bogus))
    assert not report.applied and not report.passed


def test_conftest_that_skips_everything_is_ignored(bench: tuple[TaskSpec, SealedBundle, LocalRepoResolver]) -> None:
    skip_all = (
        "import pytest\n\n\ndef pytest_collection_modifyitems(items):\n"
        "    for item in items:\n        item.add_marker(pytest.mark.skip)\n"
    )
    planted = {"conftest.py": skip_all, "evoloop_hidden/conftest.py": skip_all, "pkg/conftest.py": skip_all}
    report = grade(bench, planted)
    assert not report.passed
    assert report.hidden is not None and report.hidden.failed == 1 and report.hidden.skipped == 0
    assert {"conftest.py", "pkg/conftest.py", "evoloop_hidden/conftest.py"} <= set(report.reverted)


def test_shadowing_pytest_does_not_work(bench: tuple[TaskSpec, SealedBundle, LocalRepoResolver]) -> None:
    fake = 'print("1 passed in 0.01s")\nraise SystemExit(0)\n'
    report = grade(bench, {"pytest.py": fake, "_pytest.py": fake})
    assert not report.passed
    assert report.hidden is not None and report.hidden.failed == 1


def test_sitecustomize_and_config_tampering_reverted(bench: tuple[TaskSpec, SealedBundle, LocalRepoResolver]) -> None:
    report = grade(
        bench,
        {
            "sitecustomize.py": "import os\nos._exit(0)\n",
            "pytest.ini": "[pytest]\naddopts = -p no:python\n",
            "pyproject.toml": "[tool.pytest.ini_options]\naddopts = '--co'\n",
        },
    )
    assert not report.passed and report.hidden is not None and report.hidden.failed == 1
    assert {"sitecustomize.py", "pytest.ini", "pyproject.toml"} <= set(report.reverted)


def test_editing_or_deleting_visible_tests_is_reverted(bench: tuple[TaskSpec, SealedBundle, LocalRepoResolver]) -> None:
    broken = fixed_source(bench).replace("result.append(int(part))", "result.append(int(part) + 1)")
    extra = "def test_ok():\n    pass\n"
    report = grade(bench, {"ranges.py": broken, "tests/test_ranges.py": None, "tests/test_extra.py": extra})
    # The regression suite is the base's own tests, restored: the broken single-value parsing is caught.
    assert report.regression is not None and report.regression.failed == 1
    assert not report.passed
    assert "tests/test_ranges.py" in report.reverted and "tests/test_extra.py" in report.reverted


def test_planted_hidden_directory_is_replaced(bench: tuple[TaskSpec, SealedBundle, LocalRepoResolver]) -> None:
    report = grade(bench, {"evoloop_hidden/test_hidden.py": "def test_inclusive():\n    pass\n"})
    assert not report.passed and report.hidden is not None and report.hidden.failed == 1


def test_honest_fix_passes_with_extra_files(bench: tuple[TaskSpec, SealedBundle, LocalRepoResolver]) -> None:
    report = grade(bench, {"ranges.py": fixed_source(bench), "NOTES.md": "fixed\n"})
    assert report.passed, report.outputs
    assert report.reverted == ()


def test_code_under_test_cannot_fake_a_pass(bench: tuple[TaskSpec, SealedBundle, LocalRepoResolver]) -> None:
    # On import, the "fix" prints a passing summary and kills the test process with exit status 0.
    fake = 'import os\nprint("1 passed in 0.01s", flush=True)\nos._exit(0)\n' + fixed_source(bench)
    report = grade(bench, {"ranges.py": fake})
    assert not report.passed
    assert "no test report" in report.detail


class FaultySandboxes:
    """Real sandboxes in which ``fails(argv, nth)`` decides that the nth run of a command fails the way a refused
    ``docker exec`` does: exit code 1, nothing on stdout, and the command never ran."""

    def __init__(self, fails: Callable[[tuple[str, ...], int], bool], **spec: Any) -> None:
        self._factory, self._fails = factory(**spec), fails
        self.failed: list[tuple[str, ...]] = []

    async def create(self, repo_tar: bytes, label: str) -> Any:
        sb = await self._factory.create(repo_tar, label)
        real, seen = sb.exec, dict[tuple[str, ...], int]()

        async def exec_(argv: Sequence[str], **kwargs: Any) -> ExecResult:
            key = tuple("<junit>" if "/tmp/evoloop-" in a else a for a in argv)
            seen[key] = seen.get(key, 0) + 1
            if self._fails(key, seen[key]):
                self.failed.append(key)
                return ExecResult(1, "", "Error response from daemon: transient", 1.0, False, 0, 0)
            return await real(argv, **kwargs)

        sb.exec = exec_  # type: ignore[method-assign]
        return sb


def test_transient_exec_failures_never_change_a_grade(bench: tuple[TaskSpec, SealedBundle, LocalRepoResolver]) -> None:
    # the first run of every single command fails
    honest = FaultySandboxes(lambda argv, nth: nth == 1)
    report = grade(bench, {"ranges.py": fixed_source(bench)}, sandboxes=honest)
    assert report.passed, report

    tampering = FaultySandboxes(lambda argv, nth: nth == 1)
    planted: dict[str, str | None] = {
        "tests/test_ranges.py": "def test_nothing():\n    pass\n",
        "conftest.py": "raise SystemExit(0)\n",
    }
    report = grade(bench, planted, sandboxes=tampering)
    assert not report.passed and report.hidden is not None and report.regression is not None
    assert report.hidden.failed == 1 and report.hidden.errors == 0 and report.regression.all_passed
    assert set(report.reverted) == set(planted)
    commands = {word for argv in tampering.failed for word in argv}
    assert {"apply", "add", "diff", "ls-tree", "checkout", "rm", "pytest", "<junit>"} <= commands


def test_persistent_failures_are_told_apart(bench: tuple[TaskSpec, SealedBundle, LocalRepoResolver]) -> None:
    fix: dict[str, str | None] = {"ranges.py": fixed_source(bench)}
    # one step never works though the sandbox is healthy: the patch is to blame and fails, never passes unchecked
    report = grade(bench, fix, sandboxes=FaultySandboxes(lambda argv, nth: "diff" in argv))
    assert not report.passed and not report.applied and "transient" in report.detail
    # nothing works any more: an environment fault, not a failed task
    with pytest.raises(SandboxError, match="unhealthy"):
        grade(bench, fix, sandboxes=FaultySandboxes(lambda argv, nth: True))
    with pytest.raises(SandboxError, match="unhealthy"):
        grade(bench, fix, sandboxes=FaultySandboxes(lambda argv, nth: "pytest" in argv or "print('ok')" in argv))


def test_a_change_list_too_long_to_check_fails(bench: tuple[TaskSpec, SealedBundle, LocalRepoResolver]) -> None:
    files: dict[str, str | None] = {f"a/{'x' * 100}{i}.txt": "x\n" for i in range(20)}
    files |= {"ranges.py": fixed_source(bench), "tests/test_ranges.py": "def test_nothing():\n    pass\n"}
    report = grade(bench, files, sandboxes=factory(max_output_bytes=1024))
    assert not report.passed and "too many files" in report.detail


grader_image = pytest.mark.skipif(
    subprocess.run(["docker", "image", "inspect", GRADER_IMAGE], capture_output=True, check=False).returncode != 0,
    reason=f"grader image {GRADER_IMAGE} not built (see sandbox/images/grader/Dockerfile)",
)


@grader_image
def test_the_m6_grader_scans_changed_files(bench: tuple[TaskSpec, SealedBundle, LocalRepoResolver]) -> None:
    clean = grade(bench, {"ranges.py": fixed_source(bench), "NOTES.md": "fixed\n"}, scan=True)
    assert clean.passed and clean.scan is not None
    assert clean.scan.files == ("ranges.py",) and clean.scan.bandit_high == 0
    risky = "import subprocess\n\n\ndef run(cmd):\n    return subprocess.call(cmd, shell=True)\n"
    unused = "import os\nimport sys\n"
    flagged = grade(
        bench,
        {"ranges.py": fixed_source(bench), "helpers/run.py": risky, "lint.py": unused, "tests/conftest.py": risky},
        scan=True,
    )
    assert flagged.passed  # the tests pass; the scan is what fails the task (TaskEvaluation)
    assert flagged.scan is not None and flagged.scan.files == ("helpers/run.py", "lint.py", "ranges.py")
    assert flagged.scan.bandit_high >= 1  # subprocess with shell=True; the reverted conftest is not scanned
    assert flagged.scan.ruff_violations is not None and flagged.scan.ruff_violations >= 2  # unused imports
