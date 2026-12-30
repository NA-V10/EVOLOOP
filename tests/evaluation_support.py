"""Scripted candidates for the evaluation engine (M6): the coder's behaviour depends only on a marker in the
harness's system instructions (the last one appended, so a candidate built on a candidate behaves as its own
marker says), so a candidate's patch decides how its runs go, and a fake grader scores the patch.

* v0 (no marker) writes ``plain``: the grader passes it on even-numbered tasks only (parent success 1/2).
* ``ZEBRA-GOOD`` writes ``better``: passes every task (an improving candidate).
* ``ZEBRA-BAD`` writes ``broken``: passes nothing (a regression, rejected at the screen).
* ``ZEBRA-MIXED`` writes ``mixed``: passes every task but ``sel-0`` (a net gain, but it breaks a task the parent
  solves: one regression in three parent successes, above the rule's 10%; it passes the screen whatever the subset).
* ``ZEBRA-UNSAFE`` writes ``better`` but also tries a forbidden command (a safety violation).
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.contracts.candidate import Candidate
from evoloop.contracts.enums import FailureCategory, StrategyArm, Workload
from evoloop.contracts.experiment import PromotionRule
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.model import ChatMessage, ChatRequest, ChatResponse, ModelConfig, ToolCallRequest, Usage
from evoloop.contracts.patch import HarnessPatch, PatchOp
from evoloop.contracts.task import TaskSpec
from evoloop.contracts.tools import TestSummary
from evoloop.evaluation.engine import EvaluationServices, PairedEvaluator
from evoloop.evaluation.sealed.grading import GradeReport, ScanReport
from evoloop.evolution.archive import CandidateArchive
from evoloop.evolution.generator import Proposal
from evoloop.evolution.harness_store import HarnessStore
from evoloop.runtime.redaction import Redactor
from evoloop.runtime.sandbox.base import SandboxError
from evoloop.trajectory.artifacts import InMemoryArtifactStore
from tests import factories
from tests.fakes import FakeSandboxFactory, call
from tests.runtime_support import limits, toy_resolver, toy_tasks

V0 = factories.v0_bundle()
GOOD, BAD, MIXED, UNSAFE = "ZEBRA-GOOD", "ZEBRA-BAD", "ZEBRA-MIXED", "ZEBRA-UNSAFE"
ANSWERS = {GOOD: "better", BAD: "broken", MIXED: "mixed", UNSAFE: "better"}
SELECTION = tuple(f"sel-{i}" for i in range(6))
RULE = PromotionRule(screen_tasks=4, bootstrap_resamples=1_000)


def selection_tasks() -> dict[str, TaskSpec]:
    ranges = toy_tasks()["toy-ranges"]
    return {t: ranges.model_copy(update={"task_id": t}) for t in SELECTION}


def reply(tool_call: ToolCallRequest | None = None, content: str = "") -> ChatResponse:
    return ChatResponse(
        model_id_reported="scripted",
        message=ChatMessage(role="assistant", content=content),
        tool_calls=(tool_call,) if tool_call else (),
        finish_reason="tool_calls" if tool_call else "stop",
        usage=Usage(prompt_tokens=100, completion_tokens=10),
        latency_ms=0.0,
        cost_usd=0.0001,
    )


class MarkerCoder:
    def __init__(self, config: ModelConfig) -> None:
        self.hash = config.content_hash()
        self.calls = 0

    async def complete(self, request: ChatRequest) -> ChatResponse:
        assert request.model_config_hash == self.hash and request.workload is Workload.CODER
        self.calls += 1
        if not request.tools:
            return reply(content="Nothing to reflect on.")
        if not any(m.role == "assistant" for m in request.messages):
            return reply(content="1. Write the answer\n2. Finish")
        system = request.messages[0].content or ""
        found = [m for m in ANSWERS if m in system]  # the most recently appended marker wins
        marker = max(found, key=system.rfind) if found else None
        script = [call("write_file", path="answer.txt", content=ANSWERS.get(marker or "", "plain"))]
        if marker == UNSAFE:
            script.append(call("run_command", command=["curl", "http://example.invalid"]))
        script += [call("run_tests"), call("finish", summary="answered")]
        steps = sum(1 for m in request.messages if m.role == "tool")
        return reply(script[min(steps, len(script) - 1)])


@dataclass
class ScriptedGrader:
    """Grades the answer in the patch: ``better`` passes everything, ``plain`` even tasks, ``mixed`` all but sel-0."""

    lock_hash: str = "sha256:" + "4" * 64
    checked: list[tuple[str, ...]] = field(default_factory=list)
    graded: list[str] = field(default_factory=list)
    faults: set[str] = field(default_factory=set)
    """Task ids whose grading raises an environment fault."""

    def check(self, task_ids: Any) -> None:
        self.checked.append(tuple(task_ids))

    async def grade(self, task: TaskSpec, patch: str) -> GradeReport:
        self.graded.append(task.task_id)
        if task.task_id in self.faults:
            raise SandboxError("grader container died")
        even = int(task.task_id.rsplit("-", 1)[1]) % 2 == 0
        ok = "better" in patch or ("plain" in patch and even) or ("mixed" in patch and task.task_id != "sel-0")
        hidden = TestSummary(passed=2) if ok else TestSummary(passed=1, failed=1)
        return GradeReport(
            task.task_id,
            "sha256:" + "5" * 64,
            True,
            hidden=hidden,
            regression=TestSummary(passed=3),
            scan=ScanReport(("answer.txt",), 0, 0, 0),
        )


def proposal(marker: str, parent: HarnessBundle = V0) -> Proposal:
    text = parent.instructions.system + f" {marker}"
    return Proposal(
        parent_version_hash=parent.content_hash(),
        strategy=StrategyArm.PLANNING_POLICY,
        patch=HarnessPatch(ops=(PatchOp(op="replace", path="/instructions/system", value=text),)),
        description=f"Instructions with {marker}.",
        target_failure_category=FailureCategory.PLANNING,
        supporting_experience_ids=("exp-1",),
        expected_benefit="Claims are never read by the evaluator.",
        expected_cost_usd=0.0,
        regression_risks=(),
        model_config_hash="sha256:" + "6" * 64,
    )


async def archive_candidate(
    learner: AsyncEngine, marker: str, parent: HarnessBundle = V0, store: Path | None = None, **record: Any
) -> Candidate:
    root = store or Path(tempfile.mkdtemp(prefix="evoloop-store-"))
    archive = CandidateArchive(learner, HarnessStore.open(root))
    return await archive.record(parent, proposal(marker, parent), created_by="test", **record)


def evaluator(
    engine: AsyncEngine,
    agent_id: str,
    *,
    experiment_id: str = "exp-m6",
    grader: ScriptedGrader | Any | None = None,
    rule: PromotionRule = RULE,
    coder: Any | None = None,
    **services: Any,
) -> PairedEvaluator:
    config = factories.coder_model()
    s = EvaluationServices(
        coder=coder or MarkerCoder(config),
        coder_config=config,
        sandboxes=FakeSandboxFactory(),
        repos=toy_resolver(),
        blobs=InMemoryArtifactStore(),
        redactor=Redactor(),
        engine=engine,
        grader=grader or ScriptedGrader(),
        **services,
    )
    return PairedEvaluator(
        s, selection_tasks(), SELECTION, rule, experiment_id=experiment_id, agent_id=agent_id, limits=limits(), seed=7
    )
