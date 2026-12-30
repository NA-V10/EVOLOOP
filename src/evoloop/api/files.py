"""Read models that come from files: public benchmark manifests and tasks, and study reports."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

from evoloop.api import schemas as s
from evoloop.contracts.benchmark import BenchmarkManifest
from evoloop.contracts.task import TaskSpec

MAX_REPORT = 20_000_000


def _yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _manifests(root: Path) -> Iterator[tuple[Path, BenchmarkManifest]]:
    """Every built benchmark under ``root``. The sealed store is not one of them: it has no manifest here."""
    for path in sorted(root.glob("*/manifest.yaml")):
        if path.parent.name != "sealed":
            yield path.parent, BenchmarkManifest.model_validate(_yaml(path))


def _splits(folder: Path, manifest: BenchmarkManifest) -> dict[str, dict[str, str]]:
    """Split file name to task id to part. Splits made for another version of the benchmark are left out."""
    out = {}
    for path in sorted((folder / "splits").glob("*.yaml")):
        raw = _yaml(path)
        if raw.get("manifest_hash") != manifest.content_hash():
            continue
        parts = {
            repo: part for part in ("train", "selection", "test") for repo in raw.get(f"{part}_repositories") or ()
        }
        trial = set(raw.get("trial_tasks") or ())
        out[path.stem] = {
            t.task_id: "trial" if t.task_id in trial else parts[t.repository.name]
            for t in manifest.tasks
            if t.repository.name in parts
        }
    return out


def benchmarks(root: Path) -> list[s.BenchmarkOut]:
    return [
        s.BenchmarkOut(
            name=m.name,
            version=m.version,
            manifest_hash=m.content_hash(),
            pinned=m.pinned,
            tasks=len(m.tasks),
            families=dict(sorted(Counter(t.family for t in m.tasks).items())),
            repositories=dict(sorted(Counter(t.repository.name for t in m.tasks).items())),
            difficulty=dict(sorted(Counter(t.difficulty for t in m.tasks).items())),
            splits={name: dict(Counter(parts.values())) for name, parts in _splits(folder, m).items()},
        )
        for folder, m in _manifests(root)
    ]


def tasks(root: Path) -> list[s.TaskOut]:
    """Public task specs of every benchmark, ordered by task id."""
    out = []
    for folder, m in _manifests(root):
        difficulty = {t.task_id: t.difficulty for t in m.tasks}
        splits = _splits(folder, m)
        for raw in _yaml(folder / "tasks.yaml")["tasks"]:
            spec = TaskSpec.model_validate(raw)
            if spec.task_id in difficulty:
                named = {name: parts[spec.task_id] for name, parts in splits.items() if spec.task_id in parts}
                out.append(s.TaskOut(spec=spec, difficulty=difficulty[spec.task_id], splits=named))
    return sorted(out, key=lambda t: t.spec.task_id)


def reports(root: Path) -> dict[str, s.StudyReport]:
    """Study reports by plan hash (the last file by name wins). Files of another format are ignored."""
    out = {}
    for path in sorted(root.glob("*/report.json")):
        if path.stat().st_size > MAX_REPORT:
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if isinstance(doc, dict) and doc.get("format") == "study-report/1":
            out[str(doc["plan_hash"])] = s.StudyReport(
                plan_hash=doc["plan_hash"], file=f"{path.parent.name}/{path.name}", report=doc
            )
    return out
