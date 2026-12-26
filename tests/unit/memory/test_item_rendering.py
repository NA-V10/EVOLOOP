"""All four memory types render to text, hash for exact dedup and carry filter labels (no database needed)."""

from __future__ import annotations

import asyncio

from evoloop.analysis.analyzer import Analyzer
from evoloop.contracts.enums import FailureCategory, MemoryType, ProvenanceSource, RunOutcome, StrategyArm
from evoloop.contracts.memory import (
    Applicability,
    EpisodicMemoryItem,
    ImprovementMemoryItem,
    MemoryItem,
    ProceduralMemoryItem,
    SemanticKnowledgeItem,
)
from evoloop.contracts.skill import ProvenanceRef
from evoloop.memory.consolidation import episode_summary, pattern_confidence
from evoloop.memory.store import NEAR_DEDUP_TYPES, content_key, labels, render
from tests import factories
from tests.golden import goldens

BASE = {
    "lineage_id": "l1",
    "version": 1,
    "confidence": 0.5,
    "provenance": (ProvenanceRef(source_type=ProvenanceSource.TRAJECTORY, source_id="t1"),),
    "created_by": "test",
    "valid_from": factories.ts(0),
}


def items() -> list[MemoryItem]:
    return [
        EpisodicMemoryItem(item_id="e1", trajectory_id="t1", task_id="repo00-t00", outcome=RunOutcome.FINISHED,
                           passed=False, summary="Run ended finished and failed.", **BASE),  # type: ignore[arg-type]
        SemanticKnowledgeItem(item_id="s1", statement="Re-run the tests.",
                              applicability=Applicability(categories=(FailureCategory.TEST_INTERPRETATION,)),
                              **BASE),  # type: ignore[arg-type]
        ProceduralMemoryItem(item_id="p1", skill=factories.skill(), **BASE),  # type: ignore[arg-type]
        ImprovementMemoryItem(item_id="i1", episode_id="ep1", strategy=StrategyArm.SKILL_EXTRACTION,
                              summary="Extracted a skill.", **BASE),  # type: ignore[arg-type]
    ]  # fmt: skip


def test_every_type_renders_hashes_and_labels() -> None:
    rendered = {MemoryType(i.memory_type): (render(i), content_key(i), labels(i)) for i in items()}
    assert set(rendered) == set(MemoryType)
    for text, key, _ in rendered.values():
        assert text and key.startswith("sha256:")
    assert len({key for _, key, _ in rendered.values()}) == 4
    assert rendered[MemoryType.EPISODIC][2] == ("outcome=finished", "passed=false", "task=repo00-t00")
    assert rendered[MemoryType.SEMANTIC][2] == ("category=test_interpretation",)
    assert rendered[MemoryType.IMPROVEMENT][2] == ("strategy=skill_extraction",)
    assert factories.skill().name in rendered[MemoryType.PROCEDURAL][0]


def test_exact_dedup_key_ignores_ids_case_and_whitespace_but_not_meaning() -> None:
    s = items()[1]
    assert isinstance(s, SemanticKnowledgeItem)
    twin = s.model_copy(
        update={"item_id": "s2", "lineage_id": "l2", "confidence": 0.9, "statement": " RE-RUN  the tests. "}
    )
    assert content_key(twin) == content_key(s)
    assert content_key(s.model_copy(update={"statement": "Read the tests."})) != content_key(s)
    other_scope = s.model_copy(update={"applicability": Applicability(categories=(FailureCategory.PLANNING,))})
    assert content_key(other_scope) != content_key(s)
    e = items()[0]
    assert content_key(e.model_copy(update={"trajectory_id": "t2"})) != content_key(e)  # distinct episodes
    assert MemoryType.EPISODIC not in NEAR_DEDUP_TYPES and MemoryType.IMPROVEMENT not in NEAR_DEDUP_TYPES


def test_episode_summary_holds_the_grade_but_no_hidden_test_detail() -> None:
    g = next(x for x in goldens() if x.name == "incomplete_fix")
    exps = asyncio.run(Analyzer().analyze(g.trajectory, g.graded))
    summary = episode_summary(g.trajectory, g.graded, exps)
    assert "failed" in summary and "incorrect_modification" in summary
    assert "hidden" not in summary.lower()


def test_pattern_confidence_grows_with_independent_tasks_and_is_capped() -> None:
    values = [pattern_confidence(n) for n in range(1, 30)]
    assert values == sorted(values) and values[0] == 0.5 and max(values) == 0.9
