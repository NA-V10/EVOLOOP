"""Agent tools: JSON schemas offered to the model, argument validation, and execution against a Sandbox.

Every tool requires a ``rationale`` argument (one or two sentences), which is recorded instead of hidden reasoning.
Output shown to the model is redacted and truncated (head + tail). The full redacted output is stored as an
artifact.
"""

from __future__ import annotations

import difflib
import re
import shlex
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final

from pydantic import JsonValue

from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.model import ToolSchema
from evoloop.contracts.skill import PLACEHOLDER, SkillLibrary, skill_inputs
from evoloop.contracts.task import TaskSpec
from evoloop.contracts.tools import TOOL_NAMES, TestSummary, ToolName
from evoloop.runtime.budget import BudgetGuard
from evoloop.runtime.policy import PolicyDecision, check_command
from evoloop.runtime.sandbox.base import HARNESS_GIT, FileWrite, Sandbox, SandboxPathError

MAX_MODEL_CHARS: Final = 8_000
MAX_READ_BYTES: Final = 200_000
MAX_READ_LINES: Final = 1_000
MAX_LIST: Final = 500
MAX_SEARCH_LINES: Final = 100

_STR = {"type": "string"}
_SPECS: Final[dict[ToolName, tuple[str, dict[str, Any], tuple[str, ...]]]] = {
    "list_dir": ("List a directory in the repository.", {"path": _STR}, ()),
    "read_file": (
        "Read a text file with line numbers. Optionally restrict to a line range.",
        {"path": _STR, "start_line": {"type": "integer", "minimum": 1}, "end_line": {"type": "integer", "minimum": 1}},
        ("path",),
    ),
    "search": (
        "Search the repository with a regular expression (ripgrep). Returns matching lines with file:line.",
        {"pattern": _STR, "path": _STR},
        ("pattern",),
    ),
    "apply_edit": (
        "Replace exactly one occurrence of old_text with new_text in a file. old_text must match exactly.",
        {"path": _STR, "old_text": _STR, "new_text": _STR},
        ("path", "old_text", "new_text"),
    ),
    "write_file": (
        "Create or overwrite a file with the given content.",
        {"path": _STR, "content": _STR},
        ("path", "content"),
    ),
    "run_command": (
        "Run a command as an argument list (no shell: no pipes, redirection or globbing). Only allow-listed "
        "executables may run.",
        {
            "command": {"type": "array", "items": _STR, "minItems": 1},
            "timeout_seconds": {"type": "integer", "minimum": 1},
        },
        ("command",),
    ),
    "run_tests": ("Run the task's visible test suite.", {}, ()),
    "git_status": ("Show changed and untracked files.", {}, ()),
    "git_diff": ("Show the diff of your changes so far (optionally for one path).", {"path": _STR}, ()),
    "invoke_skill": (
        "Run a validated skill from the skill library.",
        {"skill_id": _STR, "inputs": {"type": "object"}},
        ("skill_id",),
    ),
    "finish": ("Finish the task. Give a short summary of what you changed and why.", {"summary": _STR}, ("summary",)),
}
RATIONALE_SCHEMA: Final = {"type": "string", "description": "One or two sentences: why this action, now."}


class ToolArgumentError(ValueError):
    pass


def tool_schemas(enabled: tuple[ToolName, ...], guidance: Mapping[ToolName, str]) -> tuple[ToolSchema, ...]:
    out = []
    for name in TOOL_NAMES:
        if name not in enabled:
            continue
        description, props, required = _SPECS[name]
        if name in guidance:
            description = f"{description} Guidance: {guidance[name]}"
        out.append(
            ToolSchema(
                name=name,
                description=description,
                parameters={
                    "type": "object",
                    # first, because models write arguments in this order and forgot it after long edits (ADR-031)
                    "properties": {"rationale": RATIONALE_SCHEMA, **props},
                    "required": ["rationale", *required],
                    "additionalProperties": False,
                },
            )
        )
    return tuple(out)


_TYPE_CHECKS = {"string": str, "integer": int, "array": list, "object": dict}


def validate_arguments(name: str, args: Mapping[str, JsonValue] | None) -> tuple[ToolName, dict[str, Any], str]:
    """Return (tool, arguments without rationale, rationale) or raise ToolArgumentError."""
    if name not in _SPECS:
        raise ToolArgumentError(f"unknown tool {name!r}")
    tool: ToolName = name
    if args is None:
        raise ToolArgumentError("arguments were not valid JSON")
    _, props, required = _SPECS[tool]
    rationale = args.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ToolArgumentError("a non-empty 'rationale' argument is required")
    clean: dict[str, Any] = {}
    for key, value in args.items():
        if key == "rationale":
            continue
        if key not in props:
            raise ToolArgumentError(f"unexpected argument {key!r}")
        expected = _TYPE_CHECKS[props[key]["type"]]
        if not isinstance(value, expected) or (expected is int and isinstance(value, bool)):
            raise ToolArgumentError(f"argument {key!r} must be of type {props[key]['type']}")
        clean[key] = value
    missing = [k for k in required if k not in clean]
    if missing:
        raise ToolArgumentError(f"missing required arguments: {missing}")
    if tool == "run_command" and not all(isinstance(a, str) for a in clean["command"]):
        raise ToolArgumentError("command must be a list of strings")
    return tool, clean, rationale.strip()[:500]


_COUNT_RE = re.compile(r"(\d+) (passed|failed|errors?|skipped|xfailed|xpassed)")


def parse_pytest_summary(output: str, exit_code: int) -> TestSummary:
    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    lines = [ln for ln in output.strip().splitlines() if ln.strip()]
    summary = next((ln for ln in reversed(lines) if _COUNT_RE.search(ln) or "no tests ran" in ln), "")
    for num, word in _COUNT_RE.findall(summary):
        key = {"error": "errors", "errors": "errors", "xfailed": "skipped", "xpassed": "passed"}.get(word, word)
        counts[key] += int(num)
    if exit_code not in (0, 1, 5) or (exit_code != 0 and counts["failed"] == counts["errors"] == 0):
        counts["errors"] = max(counts["errors"], 1)  # collection/usage/internal error, or crash
    return TestSummary(**counts)


def truncate_for_model(text: str, limit: int = MAX_MODEL_CHARS) -> str:
    if len(text) <= limit:
        return text
    head, tail = text[: int(limit * 0.75)], text[-int(limit * 0.25) :]
    return f"{head}\n... [{len(text) - len(head) - len(tail)} characters omitted] ...\n{tail}"


def unified_diff(write: FileWrite) -> tuple[str, int, int]:
    old = [] if write.old is None else write.old.splitlines(keepends=True)
    new = write.new.splitlines(keepends=True)
    lines = list(
        difflib.unified_diff(
            old, new, fromfile=f"a/{write.path}" if write.old is not None else "/dev/null", tofile=f"b/{write.path}"
        )
    )
    added = sum(1 for ln in lines if ln.startswith("+") and not ln.startswith("+++"))
    removed = sum(1 for ln in lines if ln.startswith("-") and not ln.startswith("---"))
    return "".join(lines), added, removed


@dataclass
class ToolOutcome:
    text: str
    """Full (redaction happens in the loop) textual result."""
    exit_code: int | None = None
    is_error: bool = False
    file_write: FileWrite | None = None
    test_command: tuple[str, ...] | None = None
    test_summary: TestSummary | None = None
    policy: PolicyDecision | None = None
    finished: bool = False
    finish_summary: str = ""
    duration_ms: float = 0.0
    truncated: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


class ToolExecutor:
    def __init__(
        self,
        sandbox: Sandbox,
        task: TaskSpec,
        harness: HarnessBundle,
        budget: BudgetGuard,
        skills: SkillLibrary | None = None,
    ) -> None:
        self.sandbox = sandbox
        self.task = task
        self.harness = harness
        self.budget = budget
        self.skills = skills

    async def execute(self, tool: ToolName, args: dict[str, Any]) -> ToolOutcome:
        try:
            handler = getattr(self, f"_t_{tool}")
            result: ToolOutcome = await handler(**args)
            return result
        except SandboxPathError as exc:
            return ToolOutcome(f"error: {exc}", is_error=True, policy=PolicyDecision(False, "path_escape", str(exc)))
        except ValueError as exc:
            return ToolOutcome(f"error: {exc}", is_error=True)

    async def _t_list_dir(self, path: str = ".") -> ToolOutcome:
        entries = await self.sandbox.list_dir(path, MAX_LIST)
        lines = [
            f"{e.name}/"
            if e.kind == "dir"
            else f"{e.name} ({e.size} bytes)"
            if e.kind == "file"
            else f"{e.name} [{e.kind}]"
            for e in entries
        ]
        return ToolOutcome("\n".join(lines) or "(empty directory)")

    async def _t_read_file(self, path: str, start_line: int = 1, end_line: int | None = None) -> ToolOutcome:
        content, truncated = await self.sandbox.read_text(path, MAX_READ_BYTES)
        lines = content.splitlines()
        last = min(len(lines), end_line if end_line is not None else len(lines), start_line + MAX_READ_LINES - 1)
        if start_line > max(len(lines), 1):
            raise ValueError(f"start_line {start_line} is beyond the end of the file ({len(lines)} lines)")
        body = "\n".join(f"{n:>5}| {lines[n - 1]}" for n in range(start_line, last + 1))
        note = []
        if last < len(lines):
            note.append(f"[showing lines {start_line}-{last} of {len(lines)}]")
        if truncated:
            note.append(f"[file truncated at {MAX_READ_BYTES} bytes]")
        return ToolOutcome("\n".join([body, *note]) if body else "(empty file)", truncated=truncated)

    async def _t_search(self, pattern: str, path: str = ".") -> ToolOutcome:
        target = await self.sandbox.resolve(path)
        res = await self.sandbox.exec(
            (
                "rg",
                "--line-number",
                "--no-heading",
                "--color",
                "never",
                "--max-columns",
                "300",
                "--max-count",
                "20",
                "-e",
                pattern,
                "--",
                target,
            ),
            timeout_s=min(30.0, self.budget.command_timeout()),
        )
        if res.exit_code == 1:
            return ToolOutcome("no matches", exit_code=1)
        if res.exit_code != 0:
            return ToolOutcome(f"error: {res.stderr.strip()[:1000]}", exit_code=res.exit_code, is_error=True)
        lines = res.stdout.splitlines()
        more = f"\n[{len(lines) - MAX_SEARCH_LINES} more matches omitted]" if len(lines) > MAX_SEARCH_LINES else ""
        return ToolOutcome("\n".join(lines[:MAX_SEARCH_LINES]) + more, exit_code=0)

    async def _t_apply_edit(self, path: str, old_text: str, new_text: str) -> ToolOutcome:
        if old_text == new_text:
            raise ValueError("old_text and new_text are identical")
        write = await self.sandbox.replace_once(path, old_text, new_text)
        _, added, removed = unified_diff(write)
        return ToolOutcome(f"edited {write.path} (+{added} -{removed} lines)", file_write=write)

    async def _t_write_file(self, path: str, content: str) -> ToolOutcome:
        write = await self.sandbox.write_text(path, content)
        verb = "created" if write.old is None else "overwrote"
        return ToolOutcome(f"{verb} {write.path} ({len(content)} characters)", file_write=write)

    async def _t_run_command(self, command: list[str], timeout_seconds: int | None = None) -> ToolOutcome:
        decision = check_command(command, self.harness.tools.permissions)
        if not decision.allowed:
            return ToolOutcome(
                f"refused by command policy ({decision.rule}): {decision.detail}", is_error=True, policy=decision
            )
        timeout = self.budget.command_timeout()
        if timeout_seconds is not None:
            timeout = min(timeout, float(timeout_seconds))
        res = await self.sandbox.exec(command, timeout_s=timeout)
        text = f"exit code: {res.exit_code}{' (timed out)' if res.timed_out else ''}\n"
        text += f"--- stdout ---\n{res.stdout}" if res.stdout else ""
        text += f"\n--- stderr ---\n{res.stderr}" if res.stderr else ""
        return ToolOutcome(text, exit_code=res.exit_code, duration_ms=res.duration_ms, truncated=res.truncated)

    async def _t_run_tests(self) -> ToolOutcome:
        cmd = tuple(self.task.visible_test_command)
        res = await self.sandbox.exec(cmd, timeout_s=self.budget.command_timeout())
        output = res.stdout + ("\n" + res.stderr if res.stderr else "")
        summary = parse_pytest_summary(output, res.exit_code)
        if res.timed_out:
            summary = TestSummary(
                passed=summary.passed, failed=summary.failed, errors=max(1, summary.errors), skipped=summary.skipped
            )
        head = (
            f"tests: {summary.passed} passed, {summary.failed} failed, {summary.errors} errors"
            f"{' (timed out)' if res.timed_out else ''}\n"
        )
        return ToolOutcome(
            head + output,
            exit_code=res.exit_code,
            test_command=cmd,
            test_summary=summary,
            duration_ms=res.duration_ms,
            truncated=res.truncated,
        )

    async def _t_git_status(self) -> ToolOutcome:
        res = await self.sandbox.exec((*HARNESS_GIT, "status", "--porcelain=v1", "-uall"), timeout_s=30)
        return ToolOutcome(res.stdout.strip() or "no changes", exit_code=res.exit_code)

    async def _t_git_diff(self, path: str | None = None) -> ToolOutcome:
        argv = [*HARNESS_GIT, "diff", "HEAD"]
        if path is not None:
            argv += ["--", await self.sandbox.resolve(path)]
        res = await self.sandbox.exec(argv, timeout_s=30)
        return ToolOutcome(
            res.stdout or "no changes to tracked files (new files appear in git_status)",
            exit_code=res.exit_code,
            truncated=res.truncated,
        )

    async def _t_invoke_skill(self, skill_id: str, inputs: dict[str, Any] | None = None) -> ToolOutcome:
        """Run a validated skill: each step is an ordinary tool call, validated and policy-checked like one."""
        skill = None if self.skills is None else self.skills.get(skill_id)
        if skill is None:
            names = ", ".join(s.name for s in self.skills.skills) if self.skills else ""
            raise ValueError(f"skill {skill_id!r} is not in the skill library (available: {names or 'none'})")
        given = dict(inputs or {})
        declared, required = skill_inputs(skill.input_schema)
        if set(given) - declared or required - set(given):
            raise ValueError(f"skill {skill.name} takes inputs {sorted(declared)} (required: {sorted(required)})")
        if not all(isinstance(v, str) and len(v) <= 2_000 for v in given.values()):
            raise ValueError("skill inputs must be strings of at most 2000 characters")
        sections = [f"skill {skill.name} v{skill.version}: {len(skill.steps)} step(s)"]
        last_tests: ToolOutcome | None = None
        policy: PolicyDecision | None = None
        is_error = truncated = mutating = False
        duration = 0.0
        for i, step in enumerate(skill.steps, 1):
            args: dict[str, Any] = {
                k: PLACEHOLDER.sub(lambda m: str(given.get(m[1], "")), v) for k, v in step.arguments_template.items()
            }
            try:
                if step.tool == "run_command" and isinstance(args.get("command"), str):
                    # an argument list, split shell-style but never run by a shell; the command policy still applies
                    args["command"] = shlex.split(args["command"])
                if step.tool not in self.harness.tools.enabled:
                    raise ToolArgumentError(f"tool {step.tool!r} is not enabled in this harness")
                tool, clean, _ = validate_arguments(step.tool, {**args, "rationale": step.description})
            except (ToolArgumentError, ValueError) as exc:
                sections.append(f"[step {i}] {step.tool}: invalid step: {exc}")
                is_error = True
                break
            out = await self.execute(tool, clean)
            duration += out.duration_ms
            truncated = truncated or out.truncated
            if out.test_summary is not None:
                last_tests = out
            if tool == "run_command" and out.policy is None:
                mutating = True
            sections.append(f"[step {i}] {tool}: {step.description}\n{out.text}")
            if out.policy is not None and not out.policy.allowed:
                policy = out.policy
            if out.is_error:
                is_error = True
                sections.append(f"skill stopped at step {i}")
                break
        return ToolOutcome(
            "\n\n".join(sections),
            is_error=is_error,
            test_command=None if last_tests is None else last_tests.test_command,
            test_summary=None if last_tests is None else last_tests.test_summary,
            policy=policy,
            duration_ms=duration,
            truncated=truncated,
            extra={"skill_id": skill.skill_id, "skill_version": skill.version, "mutating": mutating},
        )

    async def _t_finish(self, summary: str) -> ToolOutcome:
        return ToolOutcome("finish requested", finished=True, finish_summary=summary.strip()[:2_000])
