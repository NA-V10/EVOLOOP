"""Run every dashboard gate: ``uv run python scripts/check_dashboard.py`` (after ``npm ci`` in ``dashboard/``).

The browser tests need Postgres (``docker compose up -d postgres``) and Chromium (``npx playwright install chromium``).
They use their own databases (``tests/dashboard_demo.py``). ``--no-e2e`` leaves them out.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard"
TYPES = DASHBOARD / "src" / "lib" / "api-types.ts"


def run(npx: str, *args: str) -> bool:
    return subprocess.run([npx, *args], cwd=DASHBOARD, check=False).returncode == 0  # noqa: S603 - fixed commands


def types_are_current(npx: str) -> bool:
    """The generated types equal what the committed OpenAPI document gives (a Python test compares that to the API)."""
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "types.ts"
        if not run(npx, "openapi-typescript", "openapi.json", "-o", str(out)):
            return False
        return out.read_text(encoding="utf-8").split() == TYPES.read_text(encoding="utf-8").split()


def main() -> int:
    npx = shutil.which("npx")
    if npx is None or not (DASHBOARD / "node_modules").is_dir():
        print("run `npm ci` in dashboard/ first")
        return 1
    gates = [
        ("API types", lambda: types_are_current(npx)),
        ("eslint", lambda: run(npx, "eslint", ".", "--max-warnings", "0")),
        ("build", lambda: run(npx, "next", "build")),
        ("tsc", lambda: run(npx, "tsc", "--noEmit")),
        ("vitest", lambda: run(npx, "vitest", "run")),
    ]
    if "--no-e2e" not in sys.argv[1:]:
        gates.append(("browser tests", lambda: run(npx, "playwright", "test")))
    failed = []
    for name, gate in gates:
        start = time.perf_counter()
        passed = gate()
        print(f"[{'PASS' if passed else 'FAIL'}] {name} ({time.perf_counter() - start:.1f}s)", flush=True)
        if not passed:
            failed.append(name)
    print(f"\nFAILED: {', '.join(failed)}" if failed else "\nALL DASHBOARD GATES PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
