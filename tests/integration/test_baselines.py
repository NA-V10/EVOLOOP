"""M4 exit criteria, end to end against Postgres (+ in-process Qdrant) with fake models and sandboxes: B0, B1 and B2
run on a pilot split under fairness checks, and a skill goes proposed -> in_trial -> validated with recorded
evidence (paired trial runs), then changes what the agent does on the test split."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.contracts.enums import RunPurpose, SkillValidationStatus, Workload
from evoloop.contracts.experiment import ExperimentConfig
from evoloop.contracts.model import ChatMessage, ChatRequest, ChatResponse, ModelConfig, ToolCallRequest, Usage
from evoloop.contracts.task import TaskSpec
from evoloop.db.engine import make_engine
from evoloop.db.settings import EVAL_ROLE, LEARNER_ROLE, DbSettings
from evoloop.evaluation.sealed.pilot import sealed_trajectory_store
from evoloop.experiments.baselines import BaselineRunner, ExperimentError, PilotSplit, Services, results_document
from evoloop.experiments.catalog import load_yaml_contract
from evoloop.experiments.fairness import FairnessViolationError
from evoloop.memory.skills import SkillStore
from evoloop.runtime.redaction import Redactor
from evoloop.runtime.sandbox.base import SandboxError
from evoloop.runtime.spend import MeteredProvider, SpendLedger
from evoloop.trajectory.artifacts import InMemoryArtifactStore
from tests import factories
from tests.db_samples import memory_store
from tests.fakes import FakeSandboxFactory, call
from tests.pg_support import requires_postgres
from tests.runtime_support import toy_resolver, toy_tasks

pytestmark = requires_postgres

SKILL_NAME = "check_before_finish"
MARK = "checked with the skill"


class ScriptedCoder:
    """Plans, then: with a skill on offer, invokes it and records that in a file (the only thing the fake grader
    rewards); without one, runs the tests and finishes with no edit. Reflection calls get a short text."""

    def __init__(self, config: ModelConfig) -> None:
        self.hash = config.content_hash()
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ChatResponse:
        assert request.model_config_hash == self.hash and request.workload is Workload.CODER
        self.requests.append(request)
        names = {t.name for t in request.tools}
        steps = sum(1 for m in request.messages if m.role == "tool")
        if not request.tools:
            return reply(content="The tests passed; nothing else to check.")
        if not any(m.role == "assistant" for m in request.messages):
            return reply(content="1. Run the tests\n2. Finish")
        if "invoke_skill" in names:
            script = [
                call("invoke_skill", skill_id=SKILL_NAME, inputs={}),
                call("write_file", path="NOTES.md", content=MARK),
                call("run_tests"),
                call("finish", summary="checked"),
            ]
        else:
            script = [call("run_tests"), call("finish", summary="nothing to change")]
        return reply(script[min(steps, len(script) - 1)])


class ScriptedExtractor:
    def __init__(self, config: ModelConfig) -> None:
        self.hash = config.content_hash()
        self.calls = 0

    async def complete(self, request: ChatRequest) -> ChatResponse:
        assert request.model_config_hash == self.hash and request.workload is Workload.SKILL_EXTRACTOR
        self.calls += 1
        args = {
            "name": SKILL_NAME,
            "description": "Run the tests and review the diff before finishing.",
            "when": "Before calling finish.",
            "steps": [
                {"tool": "run_tests", "description": "Run the visible tests"},
                {"tool": "git_diff", "description": "Review the change"},
            ],
            "expected_outcome": "The change is verified before finishing.",
        }
        return reply(ToolCallRequest(call_id=f"x{self.calls}", name="propose_skill", arguments=args))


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


class MarkGrader:
    """Passes exactly the patches that carry the skill's mark."""

    def __init__(self) -> None:
        self.graded: list[str] = []

    async def passed(self, task: TaskSpec, patch: str) -> bool:
        self.graded.append(task.task_id)
        return MARK in patch


def pilot_tasks() -> dict[str, TaskSpec]:
    """Train and trial tasks on one toy repository, test tasks on another (repository-disjoint)."""
    toy = toy_tasks()
    ranges = toy["toy-ranges"]
    other = next(t for t in toy.values() if t.repository.name != ranges.repository.name)
    out = {}
    for i in range(6):
        out[f"train-{i}"] = ranges.model_copy(update={"task_id": f"train-{i}"})
    for i in range(2):
        out[f"trial-{i}"] = ranges.model_copy(update={"task_id": f"trial-{i}"})
    for i in range(2):
        out[f"test-{i}"] = other.model_copy(
            update={"task_id": f"test-{i}", "visible_test_command": ranges.visible_test_command}
        )
    return out


def configs(**changes: Any) -> list[ExperimentConfig]:
    out = []
    for b in ("B0", "B1", "B2"):
        cfg = factories.example_experiment(b)
        data = cfg.model_dump(mode="json")
        data["name"] = f"pilot-{b.lower()}"
        data["schedule"] = {"generations": 1, "train_batch": 6, "test_checkpoints": [0, 1]}
        data["budget"] = {"learning_usd": 1.0, "train_exposures": 20}
        data.update(changes)
        out.append(ExperimentConfig.model_validate(data))
    return out


def model_configs() -> list[ModelConfig]:
    return [load_yaml_contract(p, ModelConfig) for p in sorted((factories.CONFIGS / "models").glob("fake-*.yaml"))]


def by_workload(workload: Workload) -> ModelConfig:
    return next(c for c in model_configs() if c.workload is workload)


def make_runner(
    learner: AsyncEngine, evaluator: AsyncEngine, ledger: SpendLedger, split: PilotSplit
) -> tuple[BaselineRunner, ScriptedCoder, ScriptedExtractor, MarkGrader]:
    coder_cfg, extractor_cfg = by_workload(Workload.CODER), by_workload(Workload.SKILL_EXTRACTOR)
    coder, extractor, grader = ScriptedCoder(coder_cfg), ScriptedExtractor(extractor_cfg), MarkGrader()
    tasks = pilot_tasks()
    services = Services(
        coder=MeteredProvider(coder, coder_cfg, ledger, "coder"),
        coder_config=coder_cfg,
        extractor=MeteredProvider(extractor, extractor_cfg, ledger, "skill_extractor"),
        extractor_config=extractor_cfg,
        sandboxes=FakeSandboxFactory(tasks["train-0"].visible_test_command),
        repos=toy_resolver(),
        learner=learner,
        memory=memory_store(learner),
        sealed_runs=sealed_trajectory_store(evaluator),
        grader=grader,
        blobs=InMemoryArtifactStore(),
        redactor=Redactor(()),
        ledger=ledger,
    )
    runner = BaselineRunner(services, factories.v0_bundle(), tasks, split, model_configs())
    return runner, coder, extractor, grader


def pilot_split(manifest_hash: str) -> PilotSplit:
    tasks = pilot_tasks()
    return PilotSplit(
        name="test-pilot",
        manifest_hash=manifest_hash,
        train_repositories=("ranges",),
        test_repositories=(tasks["test-0"].repository.name,),
        train=tuple(f"train-{i}" for i in range(6)),
        test=("test-0", "test-1"),
        trial=("trial-0", "trial-1"),
    )


def with_engines(pg_db: DbSettings, body: Any) -> None:
    async def main() -> None:
        learner = make_engine(pg_db, assume_role=LEARNER_ROLE)
        evaluator = make_engine(pg_db, assume_role=EVAL_ROLE)
        owner = make_engine(pg_db)
        try:
            await body(learner, evaluator, owner)
        finally:
            for e in (learner, evaluator, owner):
                await e.dispose()

    asyncio.run(main())


def test_b0_b1_b2_run_on_the_pilot_split_and_a_skill_is_validated(pg_db: DbSettings, tmp_path: Path) -> None:
    cfgs = configs()
    split = pilot_split(cfgs[0].benchmark.manifest_hash)
    ledger = SpendLedger(tmp_path / "ledger.jsonl", 1.0)

    async def body(learner: AsyncEngine, evaluator: AsyncEngine, owner: AsyncEngine) -> None:
        runner, coder, extractor, grader = make_runner(learner, evaluator, ledger, split)
        results = await runner.run(cfgs, "t1")
        b0, b1, b2 = results

        # B0 learns nothing and so runs no train tasks; B1 and B2 run the same train batch.
        assert [len(r.train_runs) for r in results] == [0, 6, 6]
        assert len(grader.graded) == 4 + (4 + 6) + (4 + 6 + 4)  # every run is graded, by the evaluation plane
        assert all(len(r.checkpoints) == 2 and all(len(c.runs) == 2 for c in r.checkpoints) for r in results)
        assert b0.agent_versions == [factories.v0_bundle().content_hash()]
        assert len(set(b1.agent_versions) & set(b2.agent_versions)) == 0  # different overlays

        # The skill lifecycle on B2: proposed -> in_trial -> validated, with paired trial runs as evidence.
        assert extractor.calls == 1 and len(b2.skills) == 1 and b2.skills[0].decision == "validated"
        assert len(b2.trial_runs) == 4 and {r.task_id for r in b2.trial_runs} == {"trial-0", "trial-1"}
        skills = SkillStore(learner)
        stored = await skills.get(b2.skills[0].skill_id)
        assert stored.validation_status is SkillValidationStatus.VALIDATED
        (trial,) = await skills.trials(stored.skill_id)
        assert trial.paired_diff == 1.0 and trial.invocations == 2 and trial.regressions == 0
        assert not b1.skills and not b0.skills

        # Only B2's second checkpoint has the validated skill, and the (fake) grader rewards it there.
        rates = [[c.summary()["pass_rate"] for c in r.checkpoints] for r in results]
        assert rates == [[0.0, 0.0], [0.0, 0.0], [0.0, 1.0]]
        assert b2.checkpoints[1].skill_snapshot_id is not None
        assert b2.checkpoints[1].agent_version != b2.checkpoints[0].agent_version
        assert b2.memory_items.get("procedural") == 1 and b2.memory_items.get("semantic", 0) >= 1
        assert b1.memory_items == {"episodic": 6}

        # Test runs live in the sealed schema only; train and trial runs in core, scoped to their experiment.
        async with owner.connect() as conn:
            core = (
                await conn.execute(
                    sa.text("SELECT purpose, experiment_id, count(*) FROM core.trajectories GROUP BY 1, 2")
                )
            ).all()
            sealed = (await conn.execute(sa.text("SELECT purpose, count(*) FROM sealed.trajectories GROUP BY 1"))).all()
            logged = (await conn.execute(sa.text("SELECT query_text FROM core.retrieval_logs"))).scalars().all()
        assert {(p, e): n for p, e, n in core} == {
            ("train", "pilot-b1.t1"): 6,
            ("train", "pilot-b2.t1"): 6,
            ("skill_trial", "pilot-b2.t1"): 4,
        }
        assert dict(sealed) == {RunPurpose.TEST_EVAL.value: 12}
        statements = {t.statement_md[:8000] for t in pilot_tasks().values() if t.task_id.startswith("test-")}
        assert logged and not statements & set(logged)  # test-phase queries are logged as hashes only
        assert any(q.startswith("sha256:") for q in logged)

        # Every model call went through the ledger.
        entries = [json.loads(line) for line in ledger.path.read_text(encoding="utf-8").splitlines()]
        assert len(entries) == len(coder.requests) + extractor.calls
        assert {e["kind"] for e in entries} == {"coder", "skill_extractor"}

        doc = results_document(results, split, runner.settings, {"note": "test"})
        assert [c["baseline"] for c in doc["configs"]] == ["B0", "B1", "B2"]
        assert doc["trial_rule_hash"] == runner.settings.trial_rule.content_hash()
        json.dumps(doc)

    with_engines(pg_db, body)


def test_unfair_or_mismatched_configs_are_refused_before_anything_runs(pg_db: DbSettings, tmp_path: Path) -> None:
    cfgs = configs()
    split = pilot_split(cfgs[0].benchmark.manifest_hash)
    ledger = SpendLedger(tmp_path / "ledger.jsonl", 1.0)

    async def body(learner: AsyncEngine, evaluator: AsyncEngine, owner: AsyncEngine) -> None:
        runner, coder, _, _ = make_runner(learner, evaluator, ledger, split)
        unfair = [*cfgs[:2], cfgs[2].model_copy(update={"limits": cfgs[2].limits.model_copy(update={"max_steps": 99})})]
        with pytest.raises(FairnessViolationError):
            await runner.run(unfair, "t2")
        other_split = PilotSplit("x", "sha256:" + "1" * 64, ("ranges",), ("inventory",), ("train-0",), ("test-0",))
        runner.split = other_split
        with pytest.raises(ExperimentError, match="manifest"):
            await runner.run(cfgs, "t3")
        assert coder.requests == [] and not ledger.path.exists()
        async with owner.connect() as conn:
            assert (await conn.execute(sa.text("SELECT count(*) FROM core.trajectories"))).scalar() == 0

    with_engines(pg_db, body)


def test_the_ledger_stops_a_run_that_would_exceed_the_budget(pg_db: DbSettings, tmp_path: Path) -> None:
    cfgs = configs()
    split = pilot_split(cfgs[0].benchmark.manifest_hash)
    ledger = SpendLedger(tmp_path / "ledger.jsonl", cfgs[0].limits.max_usd / 2)

    async def body(learner: AsyncEngine, evaluator: AsyncEngine, owner: AsyncEngine) -> None:
        from evoloop.runtime.spend import BudgetExhaustedError

        runner, coder, _, _ = make_runner(learner, evaluator, ledger, split)
        with pytest.raises(BudgetExhaustedError):
            await runner.run(cfgs, "t4")
        assert coder.requests == []

    with_engines(pg_db, body)


class FaultyGrader(MarkGrader):
    """The grading sandbox fails for one task: an environment fault, not a result."""

    async def passed(self, task: TaskSpec, patch: str) -> bool:
        if task.task_id in ("trial-1", "test-1"):
            raise SandboxError("grading sandbox unhealthy")
        return await super().passed(task, patch)


def test_grading_faults_are_never_counted_as_failures_or_trial_evidence(pg_db: DbSettings, tmp_path: Path) -> None:
    b2 = configs()[2]
    split = pilot_split(b2.benchmark.manifest_hash)
    ledger = SpendLedger(tmp_path / "ledger.jsonl", 1.0)

    async def body(learner: AsyncEngine, evaluator: AsyncEngine, owner: AsyncEngine) -> None:
        runner, _, _, _ = make_runner(learner, evaluator, ledger, split)
        runner.s.grader = FaultyGrader()
        (result,) = await runner.run([b2], "t5")
        (skill,) = result.skills
        assert skill.decision == "rejected" and "only 1 pair" in skill.reason  # the faulted pair is dropped
        (trial,) = await SkillStore(learner).trials(skill.skill_id)
        assert [p.task_id for p in trial.pairs] == ["trial-0"]
        first = result.checkpoints[0].summary()
        assert first["runs"] == 2 and first["graded"] == 1 and first["tasks"]["test-1"] is None
        assert first["pass_rate"] == 0.0

    with_engines(pg_db, body)
