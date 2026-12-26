"""M0-T8: module boundaries (import-linter) and reward-issuer containment."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from tests.factories import ROOT

SRC = ROOT / "src" / "evoloop"


def _lint_imports_exe() -> str:
    scripts = Path(sys.executable).parent
    for name in ("lint-imports.exe", "lint-imports"):
        if (scripts / name).exists():
            return str(scripts / name)
    raise FileNotFoundError("lint-imports not installed in the active environment")


def test_import_linter_contracts_hold() -> None:
    result = subprocess.run([_lint_imports_exe()], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "4 kept, 0 broken" in result.stdout


def test_reward_issuer_hooks_confined_to_evaluation() -> None:
    allowed = {SRC / "contracts" / "evaluation.py", SRC / "evaluation" / "reward.py"}
    pattern = re.compile(r"_register_reward_issuer|reward_issuer|VerifiedReward\.model_construct")
    offenders = [
        str(p.relative_to(ROOT))
        for p in SRC.rglob("*.py")
        if p not in allowed and pattern.search(p.read_text(encoding="utf-8"))
    ]
    assert not offenders, f"reward issuer used outside the evaluation plane: {offenders}"


def test_no_model_construct_anywhere_in_src() -> None:
    # model_construct skips validation; contracts must always be validated.
    call = re.compile(r"\.model_construct\(")
    offenders = [str(p.relative_to(ROOT)) for p in SRC.rglob("*.py") if call.search(p.read_text("utf-8"))]
    assert not offenders, offenders
