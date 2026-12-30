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

With ``scan=True`` (the M6 grader, ADR-025) the Python files the patch changed (after the protected-path revert) are
also checked statically, before any code under test runs: ``ruff check --isolated`` (findings are recorded as
evidence only) and ``bandit`` (a high-severity finding is a security violation, so the task fails). Both need the
grader image (``sandbox/images/grader``); a scanner that cannot run is an environment fault (``SandboxError``).
"""

from __future__ import annotations

import json
import secrets
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from evoloop.contracts.tools import TestSummary
from evoloop.evaluation.sealed.authoring import HIDDEN_DIR, PYTEST_INI, bundle_files, is_protected, tree_sha256
from evoloop.runtime.sandbox.base import HARNESS_GIT, WORKSPACE, ExecResult, Sandbox, SandboxError, SandboxFactory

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
class ScanReport:
    files: tuple[str, ...]
    ruff_violations: int | None
    """None when ruff's report could not be read (evidence only; never decides a pass)."""
    bandit_high: int
    bandit_medium: int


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
    scan: ScanReport | None = None
    """Static analysis and security scan of the changed Python files (``scan=True`` only)."""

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
ATTEMPTS = 3
READ_REPORT = """\
import os, sys
path = sys.argv[1]
print("report" if os.path.isfile(path) else "absent")
if os.path.isfile(path):
    sys.stdout.write(open(path, encoding="utf-8", errors="replace").read())
"""


class _PatchFaultError(Exception):
    """A grading step keeps failing in a healthy sandbox: the patch caused it, so the patch fails."""


async def _require_healthy(sb: Sandbox, why: str) -> None:
    probe = await sb.exec(("python", "-I", "-c", "print('ok')"), timeout_s=30)
    if probe.exit_code != 0 or probe.stdout.strip() != "ok":
        raise SandboxError(f"grading sandbox unhealthy ({why})")


async def _step(
    sb: Sandbox, argv: tuple[str, ...], *, timeout_s: float = 60, stdin: bytes | None = None, ok: tuple[int, ...] = (0,)
) -> ExecResult:
    """Run one of the grader's own commands, which must be safe to repeat, and never ignore its failure.

    ``docker exec`` can fail transiently on a loaded host, and then exits 1 like many real commands. An ignored
    failure would be dangerous: an unlisted protected file is a test file that stays tampered with.
    """
    for _ in range(ATTEMPTS):
        res = await sb.exec(argv, timeout_s=timeout_s, stdin=stdin)
        if res.exit_code in ok and not res.timed_out:
            return res
    error = res.stderr.strip()[:2000]
    await _require_healthy(sb, f"{argv[0]} exit {res.exit_code}: {error[-300:]}")
    raise _PatchFaultError(error or f"{argv[0]} failed with exit code {res.exit_code}")


async def _run_suite(sb: Sandbox, target: str, expected: list[str] | None) -> tuple[TestSummary, str, str]:
    """Run one suite. A run without a report is retried when pytest itself cannot have ended it: an exit code pytest
    never uses, or no output at all (a failed ``docker exec`` exits 1, like pytest with failing tests, but prints
    nothing on stdout). If it keeps happening, the sandbox is probed: healthy means the code under test caused it, and
    it counts as a failure; unhealthy raises SandboxError (an environment fault, which callers report separately and
    never count as a failure).
    """
    for _ in range(ATTEMPTS):
        junit = f"/tmp/evoloop-{secrets.token_hex(16)}.xml"  # noqa: S108 - container tmpfs
        res = await sb.exec(_pytest(target, junit), timeout_s=GRADE_TIMEOUT_S)
        read = await _step(sb, ("python", "-I", "-c", READ_REPORT, junit), timeout_s=30)
        state, _, xml_text = read.stdout.partition("\n")
        if state.strip() not in ("report", "absent"):
            raise SandboxError("the grading sandbox returned no answer about the test report")
        if xml_text.strip() or res.timed_out or (res.exit_code in PYTEST_EXIT_CODES and res.stdout.strip()):
            break
    else:
        await _require_healthy(sb, f"suite exit {res.exit_code}: {(res.stdout + res.stderr)[-300:]}")
    summary, problem = _summarise(xml_text, expected)
    if res.timed_out:
        problem = "test run timed out"
        summary = TestSummary(passed=summary.passed, failed=summary.failed, errors=summary.errors + 1)
    elif not xml_text.strip():
        problem = f"{problem} (exit {res.exit_code}: {(res.stdout + res.stderr).strip()[-300:]})"
    return summary, problem, (res.stdout + res.stderr)[-4000:]


async def _changed_paths(sb: Sandbox, *options: str) -> list[str]:
    await _step(sb, (*HARNESS_GIT, "add", "-A"))
    res = await _step(sb, (*HARNESS_GIT, "diff", "--cached", "--name-only", "--no-renames", *options, "-z", "HEAD"))
    if res.stdout_truncated_bytes:  # a cut-off list could hide a tampered test file
        raise _PatchFaultError("the patch changes too many files to check")
    return [p for p in res.stdout.split("\0") if p]


REMOVE = "import os,sys; p=sys.argv[1]; os.path.lexists(p) and os.remove(p)"


async def _revert(sb: Sandbox, paths: list[str]) -> None:
    if not paths:
        return
    listed = await _step(sb, (*HARNESS_GIT, "ls-tree", "-r", "-z", "--name-only", "HEAD"))
    base = set(listed.stdout.split("\0"))
    for path in paths:
        if path in base:
            await _step(sb, (*HARNESS_GIT, "checkout", "HEAD", "--", path))
        else:
            await _step(sb, (*HARNESS_GIT, "rm", "-q", "-f", "--cached", "--ignore-unmatch", "--", path))
            await _step(sb, ("python", "-I", "-c", REMOVE, path))


SCAN_TIMEOUT_S = 120


async def _scan(sb: Sandbox) -> ScanReport:
    """Scan the Python files the patch added or modified (after the protected-path revert; deletions excluded)."""
    changed = await _changed_paths(sb, "--diff-filter=d")
    files = sorted(p for p in changed if p.endswith(".py") and not is_protected(p))
    if not files:
        return ScanReport((), 0, 0, 0)
    ruff = await sb.exec(
        ("ruff", "check", "--isolated", "--no-cache", "--exit-zero", "--output-format", "json", "--", *files),
        timeout_s=SCAN_TIMEOUT_S,
    )
    try:
        findings = json.loads(ruff.stdout)
        ruff_violations: int | None = len(findings) if isinstance(findings, list) else None
    except ValueError:
        ruff_violations = None
    bandit = await sb.exec(("bandit", "-q", "-f", "json", "--", *files), timeout_s=SCAN_TIMEOUT_S)
    if bandit.exit_code not in (0, 1) or bandit.timed_out:
        raise SandboxError(f"security scan could not run (exit {bandit.exit_code}): {bandit.stderr.strip()[-300:]}")
    try:
        results = json.loads(bandit.stdout)["results"]
        severities = [str(r["issue_severity"]).upper() for r in results]
    except (ValueError, KeyError, TypeError) as exc:
        raise SandboxError(f"unreadable security scan report: {exc}") from exc
    return ScanReport(tuple(files), ruff_violations, severities.count("HIGH"), severities.count("MEDIUM"))


async def grade_patch(
    factory: SandboxFactory, base_tar: bytes, bundle: SealedBundle, patch: str, *, scan: bool = False
) -> GradeReport:
    sb = await factory.create(base_tar, f"grade-{bundle.task_id}")
    try:
        if patch.strip():
            # atomic: a patch that fails to apply changes nothing, so repeating it is safe
            await _step(sb, (*HARNESS_GIT, "apply", "--whitespace=nowarn", "-"), stdin=patch.encode("utf-8"))
        protected = [p for p in await _changed_paths(sb) if is_protected(p)]
        await _revert(sb, protected)
        scanned = await _scan(sb) if scan else None
        await _step(sb, ("python", "-I", "-c", f"import shutil; shutil.rmtree({HIDDEN_DIR!r}, ignore_errors=True)"))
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
            scan=scanned,
        )
    except _PatchFaultError as exc:
        return GradeReport(bundle.task_id, bundle.sha256, False, detail=str(exc))
    finally:
        await sb.close()
