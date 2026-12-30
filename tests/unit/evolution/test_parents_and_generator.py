"""Parent selection (deterministic, stepping stones stay reachable) and candidate generation (the model sees only
its strategy's paths and no evaluation criteria; risk is never its call)."""

from __future__ import annotations

import asyncio
import random
from collections import Counter
from typing import Any

import pytest

from evoloop.contracts.enums import FailureCategory, StrategyArm, Workload
from evoloop.contracts.model import ChatMessage, ChatRequest, ChatResponse, ModelConfig, ToolCallRequest, Usage
from evoloop.contracts.patch import MAX_VALUE_CHARS, PatchOp
from evoloop.evolution.generator import CandidateGenerator, Evidence, editable_excerpt
from evoloop.evolution.parents import ArchiveEntry, ParentSelectionError, archive_weights, select_parent
from evoloop.experiments.catalog import load_yaml_contract
from tests import factories

A, B, C = (ArchiveEntry(f"sha256:{c * 64}", s, n) for c, s, n in (("a", 0.6, 4), ("b", 0.6, 0), ("c", None, 0)))


def test_best_prefers_score_then_fewer_children_then_hash() -> None:
    rng = random.Random(0)
    assert select_parent([A, B, C], "best", rng) == B
    assert select_parent([C, A], "best", rng) == A
    assert select_parent([B, A, C], "best", rng) == select_parent([C, B, A], "best", rng)  # order never matters


def test_archive_sampling_keeps_every_entry_reachable_and_penalises_expanded_parents() -> None:
    weights = archive_weights([A, B, C])
    assert all(w > 0 for w in weights) and weights[1] > weights[0]  # 4 children divide A's weight
    rng = random.Random(7)
    picks = Counter(select_parent([A, B, C], "archive", rng).version_hash for _ in range(3000))
    assert set(picks) == {A.version_hash, B.version_hash, C.version_hash}  # unscored C is still a stepping stone
    assert picks[B.version_hash] > picks[A.version_hash] > picks[C.version_hash]
    seq = [select_parent([A, B, C], "archive", random.Random(3)).version_hash for _ in range(5)]
    assert len(set(seq)) == 1  # deterministic for a given seed
    for rule in ("archive", "tournament"):  # and the same seed picks the same parent whatever the input order
        forward = [select_parent([A, B, C], rule, random.Random(s), tournament_size=2) for s in range(40)]
        backward = [select_parent([C, B, A], rule, random.Random(s), tournament_size=2) for s in range(40)]
        assert forward == backward and len(set(forward)) > 1


def test_tournament_and_bad_inputs() -> None:
    assert select_parent([A, B, C], "tournament", random.Random(1), tournament_size=3) == B
    for bad in ([], [A, A], [ArchiveEntry("h", 1.5, 0)], [ArchiveEntry("h", 0.5, -1)]):
        with pytest.raises(ParentSelectionError):
            select_parent(bad, "best", random.Random(0))
    with pytest.raises(ParentSelectionError):
        select_parent([A], "archive", random.Random(0), floor=0.0)
    with pytest.raises(ParentSelectionError):
        select_parent([A], "lottery", random.Random(0))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------------------- generator


def improver() -> ModelConfig:
    return load_yaml_contract(factories.CONFIGS / "models" / "fake-improver.yaml", ModelConfig)


class Scripted:
    def __init__(self, *replies: dict[str, Any] | None) -> None:
        self.replies = list(replies)
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ChatResponse:
        self.requests.append(request)
        args = self.replies.pop(0)
        calls = () if args is None else (ToolCallRequest(call_id="p", name="propose_patch", arguments=args),)
        return ChatResponse(
            model_id_reported="scripted",
            message=ChatMessage(role="assistant", content=""),
            tool_calls=calls,
            finish_reason="tool_calls" if calls else "stop",
            usage=Usage(prompt_tokens=1, completion_tokens=1),
            latency_ms=0.0,
            cost_usd=0.0,
        )


EVIDENCE = Evidence(FailureCategory.PLANNING, ("e1", "e2"), 2, "Plan before editing.", ("Re-plan when stuck.",))


def proposal(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "ops": [{"op": "replace", "path": "/planning/max_plan_steps", "value": 6}],
        "description": "Shorter plans.",
        "expected_benefit": "Less drift.",
        "expected_cost_usd": 0.01,
        "regression_risks": ["Plans may be too short"],
        "risk_level": "low",
    }
    return base | kw


def test_the_generator_shows_only_editable_paths_and_ignores_claims_it_cannot_make() -> None:
    provider = Scripted(proposal(), None, proposal(ops="nonsense"), proposal(description=""))
    gen = CandidateGenerator(provider, improver())
    out = asyncio.run(gen.propose(factories.v0_bundle(), StrategyArm.PLANNING_POLICY, EVIDENCE, n=4))
    assert len(out.proposals) == 1 and len(out.rejected) == 3
    p = out.proposals[0]
    assert p.patch.ops == (PatchOp(op="replace", path="/planning/max_plan_steps", value=6),)
    assert p.supporting_experience_ids == ("e1", "e2") and p.target_failure_category is FailureCategory.PLANNING
    assert not hasattr(p, "risk_level")  # the classifier decides risk, in the archive
    first = provider.requests[0]
    assert first.workload is Workload.IMPROVER
    user = first.messages[1].content
    assert "/planning = " in user and "/instructions/system = " in user and "/tools" not in user
    assert "Re-plan when stuck." in user
    text = " ".join(m.content for r in provider.requests for m in r.messages).lower()
    for word in ("threshold", "promotion", "hidden", "benchmark", "selection split", "test task"):
        assert word not in text  # nothing about how candidates are judged
    assert "make it different from" in provider.requests[1].messages[1].content


def test_the_generator_refuses_wrong_inputs() -> None:
    with pytest.raises(ValueError, match="improver"):
        CandidateGenerator(Scripted(), factories.coder_model())
    gen = CandidateGenerator(Scripted(), improver())
    with pytest.raises(ValueError, match="supporting"):
        asyncio.run(gen.propose(factories.v0_bundle(), StrategyArm.WORKFLOW, Evidence(FailureCategory.OTHER, (), 0)))
    out = asyncio.run(
        CandidateGenerator(
            Scripted(proposal(ops=[{"op": "add", "path": "/x", "value": "y" * (MAX_VALUE_CHARS + 1)}])), improver()
        ).propose(factories.v0_bundle(), StrategyArm.WORKFLOW, EVIDENCE)
    )
    assert out.proposals == () and "characters" in out.rejected[0]


def test_editable_excerpt_marks_absent_paths() -> None:
    text = editable_excerpt(factories.v0_bundle(), StrategyArm.SKILL_EXTRACTION)
    assert "/tools/guidance/invoke_skill = (absent; use op 'add')" in text and "/skills" not in text
