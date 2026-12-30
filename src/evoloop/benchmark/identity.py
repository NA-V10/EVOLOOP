"""What a benchmark's identity covers (ADR-028).

The identity is the content hash of the manifest. Each manifest entry pins its base tree (the repository digest), its
complete public task spec and its sealed bundle, so changing a statement, a test command, a hidden test or a reference
solution changes the identity. ``check_identity`` compares the files next to a manifest with these pins.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from evoloop.contracts.base import canonical_json, sha256_hex
from evoloop.contracts.benchmark import BenchmarkManifest
from evoloop.contracts.task import TaskSpec


class BenchmarkIdentityError(ValueError):
    """The benchmark's files are not the ones its manifest describes."""


def spec_digest(spec: TaskSpec) -> str:
    """Hash of everything the public spec says. Defaults are left out, so a later optional field keeps old hashes."""
    return "sha256:" + sha256_hex(canonical_json(spec.model_dump(mode="json", exclude_defaults=True)))


def check_identity(manifest: BenchmarkManifest, specs: Iterable[TaskSpec], lock: Mapping[str, str]) -> None:
    """Raise unless specs and lock belong to the manifest. ``lock`` maps task ids to sealed bundle hashes.

    Task ids, repositories and families are always compared; statements and bundles only if the manifest pins them.
    """
    listed = list(specs)
    by_id = {s.task_id: s for s in listed}
    ids = {t.task_id for t in manifest.tasks}
    if len(by_id) != len(listed) or set(by_id) != ids or set(lock) != ids:
        raise BenchmarkIdentityError(f"{manifest.name}: manifest, task specs and sealed lock list different tasks")
    problems = []
    for task in manifest.tasks:
        spec = by_id[task.task_id]
        if (spec.repository, spec.family) != (task.repository, task.family):
            problems.append(f"{task.task_id}: repository or family")
        if (spec.benchmark, spec.benchmark_version) != (manifest.name, manifest.version):
            problems.append(f"{task.task_id}: benchmark name or version")
        if task.spec_sha256 is not None and spec_digest(spec) != task.spec_sha256:
            problems.append(f"{task.task_id}: task spec")
        if task.bundle_sha256 is not None and lock[task.task_id] != task.bundle_sha256:
            problems.append(f"{task.task_id}: sealed bundle")
    if problems:
        raise BenchmarkIdentityError(f"{manifest.name} differs from its manifest: {'; '.join(problems)}")
