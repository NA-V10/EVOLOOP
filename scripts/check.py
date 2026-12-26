"""Run every M0 quality gate (M0-T14) with the active interpreter: ``uv run python scripts/check.py``."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(sys.executable).parent


def tool(name: str) -> str:
    for candidate in (BIN / f"{name}.exe", BIN / name):
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(f"{name} not found next to {sys.executable}")


GATES: list[tuple[str, list[str]]] = [
    ("ruff check", [tool("ruff"), "check", "."]),
    ("ruff format --check", [tool("ruff"), "format", "--check", "."]),
    ("mypy --strict (src)", [tool("mypy")]),
    ("import-linter", [tool("lint-imports")]),
    ("schema drift", [sys.executable, "-m", "evoloop.contracts.schema_export", "--check"]),
    ("pytest", [sys.executable, "-m", "pytest", "-q"]),
]


def main() -> int:
    failed: list[str] = []
    for name, cmd in GATES:
        start = time.perf_counter()
        result = subprocess.run(cmd, cwd=ROOT, check=False)  # noqa: S603 - fixed, trusted commands
        status = "PASS" if result.returncode == 0 else f"FAIL (exit {result.returncode})"
        print(f"[{status}] {name} ({time.perf_counter() - start:.1f}s)", flush=True)
        if result.returncode != 0:
            failed.append(name)
    print("\nALL GATES PASSED" if not failed else f"\nFAILED: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
