"""Command policy enforcement for ``run_command`` (defence in depth; the sandbox is the primary containment).

Commands are argument vectors, never shell strings, so pipes, redirection and command substitution do not exist.
The executable must be a bare allow-listed name (no paths, so ``/bin/sh`` cannot bypass the list), and no
deny pattern may appear in the joined command line.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from evoloop.contracts.harness import CommandPolicy

SHELLS = frozenset({"sh", "bash", "dash", "zsh", "ksh", "fish", "busybox", "env", "nohup", "setsid", "xargs"})


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    rule: str = "ok"
    detail: str = ""


def check_command(argv: Sequence[str], policy: CommandPolicy) -> PolicyDecision:
    if not argv:
        return PolicyDecision(False, "empty_command", "no executable given")
    if any(not isinstance(a, str) or "\x00" in a for a in argv):
        return PolicyDecision(False, "invalid_argument", "arguments must be strings without NUL bytes")
    exe = argv[0]
    if "/" in exe or "\\" in exe:
        return PolicyDecision(False, "path_executable", f"use a bare executable name, not a path: {exe!r}")
    if exe in SHELLS:
        return PolicyDecision(False, "shell_or_wrapper", f"{exe!r} is a shell or command wrapper")
    if exe not in policy.allowed_executables:
        return PolicyDecision(False, "not_allowlisted", f"{exe!r} is not in the allowed executables")
    joined = " ".join(argv)
    for pattern in policy.deny_patterns:
        if pattern in joined:
            return PolicyDecision(False, "deny_pattern", f"command matches denied pattern {pattern!r}")
    return PolicyDecision(True)
