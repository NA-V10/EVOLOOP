"""M0-T11: split assignment is deterministic, repository-disjoint, and seals the held-out family."""

from __future__ import annotations

import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evoloop.benchmark.splits import SplitError, assign_splits
from evoloop.contracts.benchmark import BenchmarkManifest, BenchmarkTask, SplitAssignment, SplitSpec
from evoloop.contracts.enums import Slice, Split
from evoloop.contracts.task import RepositoryRef
from tests.factories import dummy_manifest

FAMILIES = ["bugfix", "feature", "testfix", "typefix", "refactor"]


def check_invariants(manifest: BenchmarkManifest, spec: SplitSpec, a: SplitAssignment) -> None:
    by_task = {t.task_id: t for t in manifest.tasks}
    assert {e.task_id for e in a.entries} == set(by_task), "every task appears exactly once"
    # repository-disjoint: each repo's tasks are in that repo's split (or excluded)
    for e in a.entries:
        assert a.repo_splits[e.repository] in Split
        if e.split is not None:
            assert e.split is a.repo_splits[e.repository]
    assert set(a.repo_splits.values()) == set(Split), "all three splits are non-empty"
    if spec.heldout_family is not None:
        for e in a.entries:
            fam = by_task[e.task_id].family
            if e.split in (Split.TRAIN, Split.SELECTION):
                assert fam != spec.heldout_family, "held-out family leaked into train/selection"
            if e.split is Split.TEST:
                assert (e.slice is Slice.FAMILY_HELDOUT) == (fam == spec.heldout_family)
        assert any(e.slice is Slice.FAMILY_HELDOUT for e in a.entries)


def test_dummy_manifest_invariants_and_determinism() -> None:
    m = dummy_manifest()
    spec = SplitSpec(seed=7, heldout_family="refactor")
    a = assign_splits(m, spec)
    check_invariants(m, spec, a)
    assert assign_splits(m, spec) == a
    excluded = [e for e in a.entries if e.split is None]
    assert excluded and all("held-out family" in (e.excluded_reason or "") for e in excluded)


def test_input_order_does_not_matter() -> None:
    m = dummy_manifest()
    tasks = list(m.tasks)
    random.Random(3).shuffle(tasks)
    shuffled = m.model_copy(update={"tasks": tuple(tasks)})
    spec = SplitSpec(seed=11)
    assert assign_splits(m, spec).repo_splits == assign_splits(shuffled, spec).repo_splits


def test_seed_changes_assignment() -> None:
    m = dummy_manifest()
    assignments = {tuple(sorted(assign_splits(m, SplitSpec(seed=s)).repo_splits.items())) for s in range(10)}
    assert len(assignments) > 1


def test_too_few_repositories() -> None:
    m = BenchmarkManifest(
        name="x",
        version="0.0.0",
        tasks=tuple(
            BenchmarkTask(
                task_id=f"t{i}",
                repository=RepositoryRef(name=f"r{i % 2}", commit="abcdef0"),
                family="bugfix",
                difficulty="easy",
            )
            for i in range(4)
        ),
    )
    with pytest.raises(SplitError, match="three repositories"):
        assign_splits(m, SplitSpec(seed=1))


def test_unknown_heldout_family() -> None:
    with pytest.raises(SplitError, match="does not occur"):
        assign_splits(dummy_manifest(), SplitSpec(seed=1, heldout_family="nonexistent"))


@st.composite
def manifests(draw: st.DrawFn) -> BenchmarkManifest:
    n_repos = draw(st.integers(min_value=3, max_value=12))
    tasks = []
    for r in range(n_repos):
        for t in range(draw(st.integers(min_value=1, max_value=8))):
            tasks.append(
                BenchmarkTask(
                    task_id=f"r{r}-t{t}",
                    repository=RepositoryRef(name=f"r{r}", commit="abcdef0"),
                    family=draw(st.sampled_from(FAMILIES)),
                    difficulty="easy",
                )
            )
    return BenchmarkManifest(name="gen", version="0.0.0", tasks=tuple(tasks))


@settings(max_examples=75, deadline=None)
@given(m=manifests(), seed=st.integers(min_value=0, max_value=2**31), use_heldout=st.booleans())
def test_invariants_property(m: BenchmarkManifest, seed: int, use_heldout: bool) -> None:
    family = m.tasks[0].family if use_heldout else None
    spec = SplitSpec(seed=seed, heldout_family=family)
    a = assign_splits(m, spec)
    check_invariants(m, spec, a)
    assert assign_splits(m, spec) == a
