"""The reproducibility package of a study (M10, ADR-032): the data, the report and the code that made it, in one folder.

``<package>/`` holds

* ``bundles/<experiment id>/``: the export bundles, unchanged;
* ``report/``: ``report.json`` and ``report.md``, computed from those bundles;
* ``source.tar``: the committed source tree that computed them, with its lock file;
* ``PACKAGE.json``: what belongs together, by hash; ``REPRODUCE.md``: what to do with it;
* ``SHA256SUMS`` over all of it.

:func:`verify_package` needs no database, Docker, API key or sealed file. It checks the hashes, recomputes every record
that can be recomputed (``audit.py``) and compares the whole report with a new one. :func:`build_package` runs the same
checks first, so a package that would not verify is never written.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from evoloop.experiments.analysis import analyse, render
from evoloop.experiments.audit import audit, difference
from evoloop.experiments.export import SUMS, Bundle, checked_files, checksums
from evoloop.experiments.setup import ExperimentError
from evoloop.runtime.redaction import Redactor

FORMAT: Final = "package/1"
Doc = dict[str, Any]


def _json(doc: Doc) -> str:
    return json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def write_report(doc: Doc, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(_json(doc), encoding="utf-8", newline="\n")
    (out / "report.md").write_text(render(doc), encoding="utf-8", newline="\n")


def _audited(bundles: Sequence[Bundle]) -> Doc:
    """The audit of every bundle; raises if any number does not follow from its records."""
    audits = {b.root.name: audit(b) for b in bundles}
    problems = [f"{name}: {p}" for name, a in audits.items() for p in a["problems"]]
    if problems:
        shown = "\n".join(f"  {p}" for p in problems[:20])
        raise ExperimentError(f"{len(problems)} record(s) do not follow from the data:\n{shown}")
    return audits


def build_package(roots: Sequence[Path], source: bytes, commit: str, out: Path, redactor: Redactor) -> Doc:
    """Write the package of the study behind these bundles to ``out``, which must not exist yet."""
    if out.exists():
        raise ExperimentError(f"{out} already exists; a package is never overwritten")
    if redactor.holds_known_secret(source):
        raise ExperimentError("refusing to package: the source tree contains the value of a secret")
    bundles = [Bundle(r) for r in roots]
    doc = analyse(bundles)
    _audited(bundles)
    ran = sorted({b.manifest["experiment"]["environment"]["code_commit"] for b in bundles})
    package = {
        "format": FORMAT,
        "study": doc["study"],
        "kind": doc["kind"],
        "plan_hash": doc["plan_hash"],
        "bundles": {b.manifest["experiment"]["id"]: b.digest for b in bundles},
        "report_commit": commit,
        "run_commits": ran,
        "report_platform": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "source_sha256": hashlib.sha256(source).hexdigest(),
    }
    partial = out.with_name(out.name + ".partial")
    try:
        partial.mkdir(parents=True)
    except FileExistsError as exc:
        raise ExperimentError(
            f"{partial} is left over from a build that was cut off; look at it and remove it"
        ) from exc
    for b in bundles:
        shutil.copytree(b.root, partial / "bundles" / b.manifest["experiment"]["id"])
    write_report(doc, partial / "report")
    (partial / "source.tar").write_bytes(source)
    (partial / "PACKAGE.json").write_text(_json(package), encoding="utf-8", newline="\n")
    (partial / "REPRODUCE.md").write_text(_instructions(package), encoding="utf-8", newline="\n")
    (partial / SUMS).write_text(checksums(partial), encoding="utf-8", newline="\n")
    partial.rename(out)
    return package


def verify_package(root: Path) -> Doc:
    """Recompute everything in a package. Raises :class:`ExperimentError` at the first kind of thing that is wrong."""
    checked_files(root)
    try:
        package: Doc = json.loads((root / "PACKAGE.json").read_text(encoding="utf-8"))
        reported: Doc = json.loads((root / "report" / "report.json").read_text(encoding="utf-8"))
        shown = (root / "report" / "report.md").read_text(encoding="utf-8")
        source = hashlib.sha256((root / "source.tar").read_bytes()).hexdigest()
    except (OSError, ValueError) as exc:
        raise ExperimentError(f"{root} is not a complete package: {exc}") from exc
    if package.get("format") != FORMAT:
        raise ExperimentError(f"{root} has package format {package.get('format')!r}, not {FORMAT}")
    bundles = [Bundle(p) for p in sorted((root / "bundles").iterdir())]
    if {b.manifest["experiment"]["id"]: b.digest for b in bundles} != package["bundles"]:
        raise ExperimentError("the bundles are not the ones the package was built from")
    if source != package["source_sha256"]:
        raise ExperimentError("the source archive is not the one the package was built from")
    audits = _audited(bundles)
    recomputed: Doc = json.loads(_json(analyse(bundles)))
    if (found := difference(recomputed, reported)) is not None:
        raise ExperimentError(f"the report does not follow from the bundles ({found})")
    if (recomputed["study"], recomputed["plan_hash"]) != (package["study"], package["plan_hash"]):
        raise ExperimentError("the package names another study than its bundles")
    if render(reported) != shown:
        raise ExperimentError("the tables in report.md are not those of report.json")
    checked: dict[str, int] = {}
    for a in audits.values():
        for kind, n in a["checked"].items():
            checked[kind] = checked.get(kind, 0) + n
    return {
        "verified": True,
        "study": package["study"],
        "kind": package["kind"],
        "experiments": sorted(package["bundles"]),
        "records_recomputed": checked,
        "report": "identical" if recomputed == reported else "equal up to rounding in the last digits",
        "missing_runs": reported["missing_runs"],
        "deviations": len(reported["deviations"]),
    }


def _instructions(package: Doc) -> str:
    commits = ", ".join(f"`{c}`" for c in package["run_commits"])
    return f"""# Reproduce the report of study `{package["study"]}`

This package holds everything needed to recompute the report: the exported records of each learning run (`bundles/`),
the report (`report/`), and the source code that computed it (`source.tar`).

You need [uv](https://docs.astral.sh/uv/) and, once, network access: uv downloads Python and the locked packages. You do
not need a database, Docker, an API key or a GPU, and no model is called.

Run these in this folder. The source goes *next to* it, because the check refuses files it does not know:

```bash
sha256sum --check --quiet SHA256SUMS
mkdir ../evoloop-source && tar -xf source.tar -C ../evoloop-source
uv run --project ../evoloop-source --locked --no-dev evoloop experiment verify --package .
```

The last command prints `"verified": true`, or says what is wrong and exits with a nonzero status. It checks every
hash, recomputes costs, comparisons, promotion decisions, rewards, policy states and choices from the raw records, and
compares the whole report with a new one. Numbers may differ by one part in
a billion, because platforms round differently.

To write the tables again, replace `verify --package .` by `report --bundle bundles/<id> --bundle ... --out <folder>`.

## What this does not show

* **The agent runs are not repeated.** That needs the model provider, the sealed hidden tests and money, and a hosted
  model can answer differently. Each run is here as recorded.
* **The grades are taken as recorded.** Hidden tests are never published. Their output is cited by hash
  (`evidence_ref`).
* **It is not proof against forgery.** It shows that the numbers follow from the records, not that the records are real.

The runs were made with code at {commits}. The report was computed with `{package["report_commit"]}` on
{package["report_platform"]}.
"""
