"""Follow a package's own REPRODUCE.md on a clean machine: ``python scripts/check_clean_machine.py --package DIR``.

The machine is a new Linux container that has uv and nothing of this project: no checkout, no virtual environment, no
database, no Docker socket, no environment variables, no keys. It gets a copy of the package, runs the commands of the
first ``bash`` block in ``REPRODUCE.md`` exactly as written, and is then deleted. It needs the network once, to
download Python and the locked packages. Exits 0 only if every command succeeds.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

IMAGE = "ghcr.io/astral-sh/uv:0.9-bookworm-slim"


def instructions(package: Path) -> str:
    text = (package / "REPRODUCE.md").read_text(encoding="utf-8")
    block = re.search(r"```bash\n(.*?)```", text, re.DOTALL)
    if block is None:
        raise SystemExit("REPRODUCE.md has no bash block")
    return block[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", required=True, type=Path)
    package: Path = parser.parse_args().package.resolve()
    script = f"set -eu\nmkdir /work && cp -r /package /work/package && cd /work/package\n{instructions(package)}"
    argv = ["docker", "run", "--rm", "-i", "--memory", "2g", "--mount"]
    argv += [f"type=bind,source={package},target=/package,readonly", IMAGE, "bash", "-s"]
    return subprocess.run(argv, input=script.encode("utf-8"), check=False, timeout=900).returncode  # noqa: S603


if __name__ == "__main__":
    sys.exit(main())
