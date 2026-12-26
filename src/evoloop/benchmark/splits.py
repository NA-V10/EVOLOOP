"""Deterministic, repository-disjoint split assignment (ADR-003, M0-T11).

Algorithm:
1. Repositories are sorted, then shuffled with ``random.Random(seed)``, so input order never matters.
2. If a held-out family is configured, the first test repository is drawn from repositories containing it.
3. One repository is seeded into each split; the rest go, in shuffled order, to the split with the largest
   relative deficit against its target task fraction.
4. Held-out-family tasks in test repositories form the ``family_heldout`` slice; those in train/selection
   repositories are excluded (never silently moved, which would break repository disjointness).
"""

from __future__ import annotations

import random
from collections import Counter

from evoloop.contracts.benchmark import BenchmarkManifest, SplitAssignment, SplitEntry, SplitSpec
from evoloop.contracts.enums import Slice, Split


class SplitError(ValueError):
    pass


_ORDER = (Split.TEST, Split.SELECTION, Split.TRAIN)


def assign_splits(manifest: BenchmarkManifest, spec: SplitSpec) -> SplitAssignment:
    tasks = sorted(manifest.tasks, key=lambda t: t.task_id)
    counts = Counter(t.repository.name for t in tasks)
    repos = sorted(counts)
    if len(repos) < len(_ORDER):
        raise SplitError("need at least three repositories for a repository-disjoint three-way split")
    rng = random.Random(spec.seed)  # noqa: S311 - reproducible assignment, not cryptography
    rng.shuffle(repos)

    fractions = {
        Split.TRAIN: spec.fractions.train,
        Split.SELECTION: spec.fractions.selection,
        Split.TEST: spec.fractions.test,
    }
    target = {s: fractions[s] * len(tasks) for s in _ORDER}
    assigned: dict[str, Split] = {}
    load = dict.fromkeys(_ORDER, 0)

    def put(repo: str, split: Split) -> None:
        assigned[repo] = split
        load[split] += counts[repo]
        repos.remove(repo)

    if spec.heldout_family is not None:
        holders = [r for r in repos if any(t.repository.name == r and t.family == spec.heldout_family for t in tasks)]
        if not holders:
            raise SplitError(f"held-out family {spec.heldout_family!r} does not occur in the manifest")
        put(holders[0], Split.TEST)
    for split in _ORDER:
        if split not in assigned.values():
            put(repos[0], split)
    for repo in list(repos):
        split = max(_ORDER, key=lambda s: (target[s] - load[s]) / target[s])
        put(repo, split)

    entries: list[SplitEntry] = []
    for t in tasks:
        split = assigned[t.repository.name]
        heldout = spec.heldout_family is not None and t.family == spec.heldout_family
        if heldout and split is not Split.TEST:
            entries.append(
                SplitEntry(
                    task_id=t.task_id,
                    repository=t.repository.name,
                    split=None,
                    excluded_reason=f"held-out family outside test ({split.value} repository)",
                )
            )
        else:
            entries.append(
                SplitEntry(
                    task_id=t.task_id,
                    repository=t.repository.name,
                    split=split,
                    slice=Slice.FAMILY_HELDOUT if heldout else Slice.DEFAULT,
                )
            )
    return SplitAssignment(
        manifest_hash=manifest.content_hash(),
        spec_hash=spec.content_hash(),
        repo_splits=dict(sorted(assigned.items())),
        entries=tuple(entries),
    )
