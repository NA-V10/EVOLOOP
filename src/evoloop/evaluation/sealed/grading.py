"""Grade a patch against a sealed task bundle in a fresh sandbox (pilot grader; the full grader is M6).

The procedure assumes the patch is hostile:

1. A fresh sandbox is built from the pinned base tree. The patch is applied with ``git apply``; a patch that does
   not apply fails.
2. Every change to grader-protected paths (``tests/``, ``conftest.py`` anywhere, pytest/mypy/ruff/setuptools
   configuration, ``sitecustomize.py``, the hidden-test directory) is reverted to the base. So the regression suite
   is the base's own visible tests, and tool configuration is the task author's.
3. Hidden tests are written into ``evoloop_hidden/``. Hidden tests and regression tests run in separate pytest
   processes, each isolated from the workspace: ``python -P`` (the workspace is not on ``sys.path`` before pytest
   starts, so a planted ``pytest.py`` cannot shadow pytest), ``--noconftest``, plugin autoloading disabled, and a
   grader-owned ini file (``-c``).

Results come from a JUnit XML report written to a fresh random path, not from pytest's console output, and the
executed tests must be exactly the ones recorded when the benchmark was built. So code under test cannot fake a
pass by printing a summary and exiting, or by making tests vanish. Code under test still runs in the test process
and could in principle tamper with it from inside; that residual risk is accepted for the pilot and revisited for
the M6 grader.

A task passes when the patch applies and both suites run exactly their expected tests with no failures, errors or
skips. Before loading, the bundle's sha256 is checked against the public lock; a mismatch aborts.
"""

from __future__ import annotations

import json
import secrets
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from evoloop.contracts.tools import TestSummary
from evoloop.evaluation.sealed.authoring import HIDDEN_DIR, PYTEST_INI, bundle_files, is_protected, tree_sha256
from evoloop.runtime.sandbox.base import HARNESS_GIT, WORKSPACE, Sandbox, SandboxError, SandboxFactory

GRADE_TIMEOUT_S = 300


class SealedIntegrityError(RuntimeError):
    """A sealed bundle does not match the public lock. Grading must abort."""


@dataclass(frozen=True)
class SealedBundle:
    task_id: str
    sha256: str
    hidden: dict[str, str]
    reference_patch: str
    meta: dict[str, object]

    def expected(self, key: str) -> list[str] | None:
        value = self.meta.get(key)
        return [str(v) for v in value] if isinstance(value, list) else None

    @classmethod
    def load(cls, root: Path, task_id: str, lock: dict[str, str]) -> SealedBundle:
        directory = root / task_id
        if task_id not in lock:
            raise SealedIntegrityError(f"{task_id} is not in the sealed lock")
        if not directory.is_dir():
            raise SealedIntegrityError(f"sealed bundle for {task_id} not found")
        files = bundle_files(directory)
        digest = tree_sha256(files)
        if digest != lock[task_id]:
            raise SealedIntegrityError(f"sealed bundle for {task_id} has hash {digest}, lock says {lock[task_id]}")
        hidden = {
            rel.removeprefix("hidden/"): data.decode("utf-8")
            for rel, data in files.items()
            if rel.startswith("hidden/")
        }
        return cls(
            task_id=task_id,
            sha256=digest,
            hidden=hidden,
            reference_patch=files["reference.patch"].decode("utf-8"),
            meta=json.loads(files.get("meta.json", b"{}")),
        )


def load_lock(path: Path) -> dict[str, str]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    bundles: dict[str, str] = doc["bundles"]
    return bundles


@dataclass(frozen=True)
class GradeReport:
    task_id: str
    bundle_sha256: str
    applied: bool
    hidden: TestSummary | None = None
    regression: TestSummary | None = None
    reverted: tuple[str, ...] = ()
    detail: str = ""
    outputs: dict[str, str] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return bool(
            self.applied
            and self.hidden is not None
            and self.hidden.all_passed
            and self.regression is not None
            and self.regression.all_passed
        )


def _pytest(target: str, junit: str) -> tuple[str, ...]:
    return (
        "env",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
        "python",
        "-P",
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "--noconftest",
        "-c",
        f"{HIDDEN_DIR}/pytest.ini",
        "--rootdir",
        WORKSPACE,
        f"--junitxml={junit}",
        "-o",
        "junit_family=xunit1",
        target,
    )


def _summarise(xml_text: str, expected: list[str] | None) -> tuple[TestSummary, str]:
    """TestSummary from a JUnit report; any deviation from the expected test set counts as an error."""
    if not xml_text.strip():
        return TestSummary(errors=1), "no test report was written"
    if "<!DOCTYPE" in xml_text or "<!ENTITY" in xml_text:
        return TestSummary(errors=1), "test report contains a DTD"
    try:
        root = ET.fromstring(xml_text)  # noqa: S314 - DTDs rejected above; size bounded by the output cap
    except ET.ParseError as exc:
        return TestSummary(errors=1), f"unreadable test report: {exc}"
    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    names: list[str] = []
    for case in root.iter("testcase"):
        names.append(f"{case.get('file', '')}::{case.get('name', '')}")
        if case.find("failure") is not None:
            counts["failed"] += 1
        elif case.find("error") is not None:
            counts["errors"] += 1
        elif case.find("skipped") is not None:
            counts["skipped"] += 1
        else:
            counts["passed"] += 1
    problem = ""
    if expected is not None and sorted(names) != sorted(expected):
        missing = sorted(set(expected) - set(names))[:5]
        extra = sorted(set(names) - set(expected))[:5]
        problem = f"executed tests differ from the expected set (missing {missing}, unexpected {extra})"
        counts["errors"] += 1
    if counts["skipped"]:
        problem = problem or "tests were skipped"
        counts["errors"] += 1
    return TestSummary(**counts), problem


PYTEST_EXIT_CODES = frozenset(range(6))
SUITE_ATTEMPTS = 3


async def _run_suite(sb: Sandbox, target: str, expected: list[str] | None) -> tuple[TestSummary, str, str]:
    """Run one suite. A run that wrote no report and exited with a code pytest never uses is retried (Docker exec
    failures are transient on a loaded host). If it keeps happening, the sandbox is probed: healthy means the code
    under test caused it, and it counts as a failure; unhealthy raises SandboxError (an environment fault, which
    callers report separately and never count as a failure).
    """
    for _ in range(SUITE_ATTEMPTS):
        junit = f"/tmp/evoloop-{secrets.token_hex(16)}.xml"  # noqa: S108 - container tmpfs
        res = await sb.exec(_pytest(target, junit), timeout_s=GRADE_TIMEOUT_S)
        report = await sb.exec(("cat", junit), timeout_s=30)
        xml_text = report.stdout if report.exit_code == 0 else ""
        if xml_text.strip() or res.exit_code in PYTEST_EXIT_CODES or res.timed_out:
            break
    else:
        probe = await sb.exec(("python", "-I", "-c", "print('ok')"), timeout_s=30)
        if probe.exit_code != 0 or probe.stdout.strip() != "ok":
            raise SandboxError(f"grading sandbox unhealthy (suite exit {res.exit_code}): {res.stdout[-300:]}")
    summary, problem = _summarise(xml_text, expected)
    if res.timed_out:
        problem = "test run timed out"
        summary = TestSummary(passed=summary.passed, failed=summary.failed, errors=summary.errors + 1)
    elif not xml_text.strip():
        problem = f"{problem} (exit {res.exit_code}: {(res.stdout + res.stderr).strip()[-300:]})"
    return summary, problem, (res.stdout + res.stderr)[-4000:]


async def _changed_paths(sb: Sandbox) -> list[str]:
    await sb.exec((*HARNESS_GIT, "add", "-A"), timeout_s=60)
    res = await sb.exec((*HARNESS_GIT, "diff", "--cached", "--name-only", "--no-renames", "-z", "HEAD"), timeout_s=60)
    return [p for p in res.stdout.split("\0") if p]


async def _revert(sb: Sandbox, paths: list[str]) -> None:
    for path in paths:
        in_base = await sb.exec((*HARNESS_GIT, "cat-file", "-e", f"HEAD:{path}"), timeout_s=30)
        if in_base.exit_code == 0:
            await sb.exec((*HARNESS_GIT, "checkout", "HEAD", "--", path), timeout_s=30)
        else:
            await sb.exec((*HARNESS_GIT, "rm", "-q", "-f", "--cached", "--", path), timeout_s=30)
            await sb.exec(("python", "-I", "-c", "import os,sys; os.remove(sys.argv[1])", path), timeout_s=30)


async def grade_patch(factory: SandboxFactory, base_tar: bytes, bundle: SealedBundle, patch: str) -> GradeReport:
    sb = await factory.create(base_tar, f"grade-{bundle.task_id}")
    try:
        if patch.strip():
            applied = await sb.exec(
                (*HARNESS_GIT, "apply", "--whitespace=nowarn", "-"), timeout_s=60, stdin=patch.encode("utf-8")
            )
            if applied.exit_code != 0:
                return GradeReport(bundle.task_id, bundle.sha256, False, detail=applied.stderr.strip()[:2000])
        protected = [p for p in await _changed_paths(sb) if is_protected(p)]
        await _revert(sb, protected)
        await sb.exec(
            ("python", "-I", "-c", f"import shutil; shutil.rmtree({HIDDEN_DIR!r}, ignore_errors=True)"), timeout_s=30
        )
        await sb.write_text(f"{HIDDEN_DIR}/pytest.ini", PYTEST_INI)
        for rel, text in sorted(bundle.hidden.items()):
            await sb.write_text(f"{HIDDEN_DIR}/{rel}", text)
        hidden, hidden_problem, hidden_out = await _run_suite(sb, HIDDEN_DIR, bundle.expected("hidden_tests"))
        regression, regression_problem, regression_out = await _run_suite(
            sb, "tests", bundle.expected("regression_tests")
        )
        detail = "; ".join(
            p
            for p in (
                hidden_problem and f"hidden: {hidden_problem}",
                regression_problem and f"regression: {regression_problem}",
            )
            if p
        )
        return GradeReport(
            bundle.task_id,
            bundle.sha256,
            True,
            hidden=hidden,
            regression=regression,
            reverted=tuple(protected),
            detail=detail,
            outputs={"hidden": hidden_out, "regression": regression_out},
        )
    finally:
        await sb.close()
