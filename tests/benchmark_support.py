"""A synthetic sealed benchmark source built in a temp dir, so authoring and grading tests run without the private
EvoBench sources (which a fresh clone does not have)."""

from __future__ import annotations

from pathlib import Path

import yaml

UPSTREAM_RANGES = '''"""Parse ranges such as "1-3,7"."""


def parse_range(spec: str) -> list[int]:
    result: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-", 1))
            result.extend(range(lo, hi + 1))
        else:
            result.append(int(part))
    return result
'''
VISIBLE_TEST = """from ranges import parse_range


def test_single_values():
    assert parse_range("4,9") == [4, 9]
"""
HIDDEN_TEST = """from ranges import parse_range


def test_inclusive():
    assert parse_range("1-3") == [1, 2, 3]
"""


def write_source(root: Path, *, extra_edits: list[dict[str, object]] | None = None) -> Path:
    src = root / "source"
    (src / "upstream" / "ranges" / "tests").mkdir(parents=True)
    (src / "upstream" / "ranges" / "ranges.py").write_text(UPSTREAM_RANGES, encoding="utf-8", newline="\n")
    (src / "upstream" / "ranges" / "tests" / "test_ranges.py").write_text(VISIBLE_TEST, encoding="utf-8", newline="\n")
    task = src / "tasks" / "ranges-inclusive"
    (task / "hidden").mkdir(parents=True)
    (task / "hidden" / "test_hidden.py").write_text(HIDDEN_TEST, encoding="utf-8", newline="\n")
    spec = {
        "task_id": "ranges-inclusive",
        "repo": "ranges",
        "family": "bugfix",
        "difficulty": "easy",
        "statement_md": "Ranges are inclusive: `1-3` means 1, 2, 3.",
        "expect_visible_on_base": "pass",
        "edits": [{"path": "ranges.py", "old": "range(lo, hi + 1)", "new": "range(lo, hi)"}, *(extra_edits or [])],
    }
    (task / "task.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8", newline="\n")
    return src
