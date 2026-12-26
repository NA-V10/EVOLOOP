"""Export contract JSON Schemas: ``python -m evoloop.contracts.schema_export [--check] [--out schemas]``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evoloop.contracts.registry import SCHEMA_TARGETS, json_schema_for


def render_all() -> dict[str, str]:
    return {
        f"{name}.json": json.dumps(json_schema_for(name), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        for name in sorted(SCHEMA_TARGETS)
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("schemas"))
    parser.add_argument("--check", action="store_true", help="fail if committed schemas differ")
    args = parser.parse_args(argv)
    out: Path = args.out
    rendered = render_all()
    if args.check:
        stale = sorted(
            name
            for name, text in rendered.items()
            if not (out / name).exists() or (out / name).read_text(encoding="utf-8") != text
        )
        extra = sorted(p.name for p in out.glob("*.json") if p.name not in rendered) if out.exists() else []
        if stale or extra:
            print(f"schema drift: stale={stale} unexpected={extra}", file=sys.stderr)
            return 1
        return 0
    out.mkdir(parents=True, exist_ok=True)
    for name, text in rendered.items():
        (out / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {len(rendered)} schemas to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
