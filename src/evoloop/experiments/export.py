"""Export bundles (data-model.md section 5): everything a completed experiment produced, as sorted JSON lines.

``<out>/<experiment id>/`` holds ``manifest.json``, one ``.jsonl`` file per kind of record, the final patches and
policy states under ``artifacts/``, and ``SHA256SUMS`` over all of it. The same experiment always exports to the same
bytes. Two things never leave:

* **hidden tests.** Grading evidence contains their output, so it is referenced by hash (``evidence_ref``) only;
* **secrets.** Runs are redacted when they are stored; here every file is checked again, and a bundle in which the
  redactor still finds something is not written.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, Final

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from evoloop.contracts.protocols import ArtifactStore
from evoloop.db import sealed_tables as sealed
from evoloop.db import tables as core
from evoloop.experiments.journal import COMPLETED
from evoloop.experiments.setup import ExperimentError
from evoloop.runtime.redaction import Redactor

FORMAT: Final = "export/1"
SUMS: Final = "SHA256SUMS"
Record = dict[str, Any]


def _plain(value: Any) -> Any:
    return value.isoformat() if isinstance(value, datetime) else str(value)


def _dump(record: Any) -> str:
    return json.dumps(record, sort_keys=True, ensure_ascii=False, default=_plain)


async def _rows(conn: AsyncConnection, stmt: sa.Select[Any]) -> list[Record]:
    found = [dict(r._mapping) for r in await conn.execute(stmt)]
    return sorted(found, key=_dump)


async def _collect(conn: AsyncConnection, experiment_id: str) -> dict[str, list[Record]]:
    """The record files, by name. Reads both schemas (evaluation or operator login)."""
    out: dict[str, list[Record]] = {"trajectories": [], "events": []}
    for tables in (core.core_trajectories, sealed.sealed_trajectories):
        t, ev = tables.trajectories, tables.events
        out["trajectories"] += await _rows(conn, sa.select(t).where(t.c.experiment_id == experiment_id))
        out["events"] += await _rows(
            conn, sa.select(ev).join(t, t.c.id == ev.c.trajectory_id).where(t.c.experiment_id == experiment_id)
        )
    runs = core.core_trajectories.trajectories
    out["experiences"] = await _rows(
        conn,
        sa.select(core.experiences, core.cluster_members.c.cluster_id)
        .join(runs, runs.c.id == core.experiences.c.trajectory_id)
        .outerjoin(core.cluster_members, core.cluster_members.c.experience_id == core.experiences.c.id)
        .where(runs.c.experiment_id == experiment_id),
    )

    async def scoped(table: sa.Table, column: str = "scope") -> list[Record]:
        return await _rows(conn, sa.select(table).where(table.c[column] == experiment_id))

    out["memory"] = await scoped(core.memory_items)
    out["skills"] = await scoped(core.skills)
    out["skill_trials"] = await _rows(
        conn,
        sa.select(core.skill_trials)
        .join(core.skills, core.skills.c.id == core.skill_trials.c.skill_id)
        .where(core.skills.c.scope == experiment_id),
    )
    out["candidates"] = await scoped(core.candidates)
    out["policies"] = await scoped(core.learning_policies, "family")
    out["choices"] = await scoped(core.strategy_choices, "experiment_id")
    out["rewards"] = await _rows(
        conn,
        sa.select(core.verified_rewards)
        .join(core.strategy_choices, core.strategy_choices.c.id == core.verified_rewards.c.choice_id)
        .where(core.strategy_choices.c.experiment_id == experiment_id),
    )
    out["promotions"] = await scoped(core.promotions, "experiment_id")
    bench = sealed.benchmark_runs
    out["benchmark_runs"] = await scoped(bench, "experiment_id")
    out["evaluations"] = await _rows(
        conn,
        sa.select(sealed.task_evaluations)
        .join(bench, bench.c.id == sealed.task_evaluations.c.benchmark_run_id)
        .where(bench.c.experiment_id == experiment_id),
    )
    out["comparisons"] = await _rows(
        conn,
        sa.select(sealed.evaluation_comparisons)
        .join(bench, bench.c.id == sealed.evaluation_comparisons.c.parent_run_id)
        .where(bench.c.experiment_id == experiment_id),
    )
    out["results"] = await scoped(sealed.experiment_results, "experiment_id")
    out["steps"] = await scoped(sealed.experiment_steps, "experiment_id")
    versions = {r["agent_version_hash"] for r in (*out["trajectories"], *out["results"])}
    for c in out["candidates"]:
        versions |= {c["parent_version_hash"], c["child_version_hash"]} - {None}
    out["agent_versions"] = await _rows(
        conn, sa.select(core.agent_versions).where(core.agent_versions.c.content_hash.in_(versions))
    )
    return out


def _files(root: Path) -> dict[str, Path]:
    return {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()}


def checksums(root: Path) -> str:
    """The content of ``SHA256SUMS`` for every file under ``root`` (readable by ``sha256sum --check``)."""
    files = _files(root)
    return "".join(f"{hashlib.sha256(files[n].read_bytes()).hexdigest()}  {n}\n" for n in sorted(files) if n != SUMS)


def checked_files(root: Path) -> str:
    """The digest of a folder whose files are exactly those listed in its ``SHA256SUMS``, unchanged; raises if not."""
    try:
        listed = (root / SUMS).read_text(encoding="utf-8")
    except OSError as exc:
        raise ExperimentError(f"{root} is not an export bundle or package: {exc}") from exc
    sums = {name: digest for digest, _, name in (line.partition("  ") for line in listed.splitlines())}
    files = {n: p for n, p in _files(root).items() if n != SUMS}
    if files.keys() != sums.keys():
        raise ExperimentError(f"{root}: files differ from {SUMS}: {sorted(files.keys() ^ sums.keys())[:5]}")
    for name, digest in sums.items():
        if hashlib.sha256(files[name].read_bytes()).hexdigest() != digest:
            raise ExperimentError(f"{root / name} was changed after the export")
    return "sha256:" + hashlib.sha256(listed.encode("utf-8")).hexdigest()


def _write(root: Path, files: Mapping[str, bytes], redactor: Redactor) -> None:
    for name, data in files.items():
        if redactor.redact_bytes(data) != data:
            raise ExperimentError(f"refusing to export: {name} contains something that looks like a secret")
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (root / SUMS).write_text(checksums(root), encoding="utf-8", newline="\n")


async def export_experiment(
    engine: AsyncEngine,
    blobs: ArtifactStore,
    experiment_id: str,
    out: Path,
    redactor: Redactor,
    repositories: Mapping[str, str],
) -> Path:
    """Write the bundle of one completed experiment and return its directory, which must not exist yet.
    ``repositories`` maps test tasks to their repository (the bootstrap resamples within repositories)."""
    root = out / experiment_id
    if root.exists():
        raise ExperimentError(f"{root} already exists; an export is never overwritten")
    async with engine.connect() as conn:
        e = sealed.experiments
        row = (await conn.execute(sa.select(e).where(e.c.id == experiment_id))).first()
        if row is None:
            raise ExperimentError(f"no experiment {experiment_id}")
        records = await _collect(conn, experiment_id)
    steps = {s["key"]: s["payload"] for s in records["steps"]}
    if COMPLETED not in steps:
        raise ExperimentError(f"experiment {experiment_id} is not completed; resume it first")
    refs = {t["final_patch_ref"] for t in records["trajectories"]} | {p["state_hash"] for p in records["policies"]}
    manifest = {
        "format": FORMAT,
        "experiment": dict(row._mapping),
        "completed": steps[COMPLETED],
        "deviations": [steps[k] | {"step": k} for k in sorted(steps) if k.startswith("environment/")],
        "models_reported": sorted(
            {r["payload"]["model_id_reported"] for r in records["events"] if r["type"] == "model_call"}
        ),
        "test_repositories": dict(sorted(repositories.items())),
        "counts": {k: len(v) for k, v in sorted(records.items())},
    }
    files = {f"{k}.jsonl": "".join(_dump(r) + "\n" for r in v).encode("utf-8") for k, v in records.items()}
    files["manifest.json"] = (
        json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False, default=_plain) + "\n"
    ).encode("utf-8")
    for ref in sorted(r for r in refs if r):
        files[f"artifacts/{ref.removeprefix('sha256:')}"] = blobs.get(ref)
    _write(root, files, redactor)
    return root


class Bundle:
    """A verified export. Reading fails if any file is missing, changed or not listed in ``SHA256SUMS``."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.digest = checked_files(root)
        self.manifest: Record = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("format") != FORMAT:
            raise ExperimentError(f"{root} has export format {self.manifest.get('format')!r}, not {FORMAT}")

    def records(self, name: str) -> Iterable[Record]:
        with (self.root / f"{name}.jsonl").open(encoding="utf-8", newline="\n") as fh:
            return [json.loads(line) for line in fh]
