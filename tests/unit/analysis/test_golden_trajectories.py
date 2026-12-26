"""M3 exit criteria: golden trajectories yield exactly the expected categories from the deterministic extractors, and
environment faults are never attributed to the model."""

from __future__ import annotations

import asyncio

import pytest

from evoloop.analysis.analyzer import AnalysisRefusedError, Analyzer
from evoloop.analysis.attribution import attribution_for
from evoloop.analysis.extractors import ENVIRONMENT_SIGNALS, SIGNALS, Finding
from evoloop.contracts.enums import AnalyzerSource, Attribution, ExperienceKind, RunPurpose
from tests.golden import Golden, Run, goldens

GOLDENS = goldens()


def findings(g: Golden) -> set[tuple[str, object, Attribution]]:
    report = asyncio.run(Analyzer(artifacts=g.artifacts).report(g.trajectory, g.graded, g.tags))
    return {(d.signal or "", d.experience.category, d.experience.attribution) for d in report.diagnoses}


@pytest.mark.parametrize("golden", GOLDENS, ids=[g.name for g in GOLDENS])
def test_golden_trajectory_yields_expected_findings(golden: Golden) -> None:
    assert findings(golden) == set(golden.expected)


def test_goldens_cover_every_signal() -> None:
    covered = {signal for g in GOLDENS for signal, _, _ in g.expected}
    assert covered == set(SIGNALS)


@pytest.mark.parametrize(
    "golden", [g for g in GOLDENS if any(s in ENVIRONMENT_SIGNALS for s, _, _ in g.expected)], ids=lambda g: g.name
)
def test_environment_faults_are_never_attributed_to_the_model(golden: Golden) -> None:
    report = asyncio.run(Analyzer(artifacts=golden.artifacts).report(golden.trajectory, golden.graded))
    assert report.attribution is Attribution.ENVIRONMENT
    for e in report.experiences:
        if e.kind is not ExperienceKind.SUCCESS:
            assert e.attribution is Attribution.ENVIRONMENT, e


def test_experiences_cite_real_events_and_are_deterministic() -> None:
    for g in GOLDENS:
        first = asyncio.run(Analyzer(artifacts=g.artifacts).analyze(g.trajectory, g.graded, g.tags))
        again = asyncio.run(Analyzer(artifacts=g.artifacts).analyze(g.trajectory, g.graded, g.tags))
        strip = [e.model_copy(update={"experience_id": "x"}) for e in first]
        assert strip == [e.model_copy(update={"experience_id": "x"}) for e in again]
        seqs = {e.seq for e in g.trajectory.events}
        for e in first:
            assert e.analyzer is AnalyzerSource.DETERMINISTIC
            assert all(ref.seq in seqs for ref in e.evidence)


def test_lessons_are_general() -> None:
    """Lessons must transfer across tasks: no task ids, file names or code from the run."""
    for g in GOLDENS:
        for e in asyncio.run(Analyzer(artifacts=g.artifacts).analyze(g.trajectory, g.graded, g.tags)):
            if e.lesson:
                assert g.trajectory.task_id not in e.lesson and ".py" not in e.lesson


@pytest.mark.parametrize("purpose", [RunPurpose.PILOT, RunPurpose.SELECTION_EVAL, RunPurpose.TEST_EVAL])
def test_pilot_and_sealed_runs_are_never_analyzed(purpose: RunPurpose) -> None:
    """ADR-017: pilot trajectories are never consumed by learning; sealed runs are evaluation-only."""
    traj = Run(purpose=purpose).start().read("m.py").build()
    with pytest.raises(AnalysisRefusedError):
        asyncio.run(Analyzer().analyze(traj))


@pytest.mark.parametrize("signal", sorted(ENVIRONMENT_SIGNALS))
@pytest.mark.parametrize("gate", list(Attribution))
def test_an_environment_finding_is_the_environments_whatever_the_gate(signal: str, gate: Attribution) -> None:
    assert attribution_for(Finding(signal, (0,)), gate) is Attribution.ENVIRONMENT
