"""A small study on scripted agents (M8): B0 to B4 on fake sandboxes, with outcomes known in advance.

The coder's answer depends only on what it is given, and the grader scores the answer by task number ``i``:

* nothing: ``plain`` passes even tasks (1/2 of them);
* with a validated skill: it invokes the skill and writes ``skilled``, which also passes ``i % 4 == 1`` (3/4);
* ``ZEBRA-GOOD`` in the system prompt: ``better`` passes everything. ``ZEBRA-BAD``: ``broken`` passes nothing.

The improver proposes ``ZEBRA-GOOD`` for the planning-policy arm and ``ZEBRA-BAD`` for the semantic-consolidation arm,
so the best arm is known. ``ZEBRA-ASK`` mode makes it propose a high-risk change that needs a human instead.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.contracts.enums import RunPurpose, Workload
from evoloop.contracts.experiment import ExperimentConfig
from evoloop.contracts.ids import new_id
from evoloop.contracts.model import ChatRequest, ChatResponse, ModelConfig, ToolCallRequest
from evoloop.contracts.study import AnalysisPlan, CheckpointResult, Contrast, EnvironmentManifest, PlannedRun, StudyPlan
from evoloop.contracts.task import TaskSpec
from evoloop.contracts.tools import TestSummary
from evoloop.db.engine import make_engine
from evoloop.db.sealed_tables import sealed_trajectories
from evoloop.db.settings import EVAL_ROLE, LEARNER_ROLE, DbSettings
from evoloop.evaluation.engine import task_evaluation
from evoloop.evaluation.sealed.grading import GradeReport, ScanReport
from evoloop.evolution.harness_store import HarnessStore
from evoloop.experiments.analysis import analyse
from evoloop.experiments.catalog import load_yaml_contract
from evoloop.experiments.export import Bundle, export_experiment
from evoloop.experiments.journal import ExperimentLog, Step
from evoloop.experiments.manager import ExperimentManager
from evoloop.experiments.setup import LearningSettings, PilotSplit, Services
from evoloop.runtime.redaction import Redactor
from evoloop.runtime.sandbox.base import SandboxError
from evoloop.runtime.spend import MeteredProvider, SpendLedger
from evoloop.trajectory.artifacts import LocalArtifactStore
from evoloop.trajectory.store import TrajectoryStore
from tests import factories
from tests.db_samples import memory_store, sample_trajectory, tracking_store
from tests.evaluation_support import BAD, GOOD, reply
from tests.fakes import FakeSandboxFactory, call
from tests.runtime_support import toy_resolver, toy_tasks

SKILL = "check_before_finish"
SEALED_MARK = "SEALED-TASK-STATEMENT"
ARMS = ["planning_policy", "semantic_consolidation"]
COUNTS = {"train": 4, "trial": 2, "sel": 4, "test": 4}


class ScriptedCoder:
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
        marker = max((m for m in (GOOD, BAD) if m in system), key=system.rfind, default=None)
        skilled = "invoke_skill" in {t.name for t in request.tools}
        answer = {GOOD: "better", BAD: "broken", None: "skilled" if skilled else "plain"}[marker]
        script = [call("invoke_skill", skill_id=SKILL, inputs={})] if skilled else []
        script += [call("write_file", path="answer.txt", content=answer), call("run_tests")]
        script.append(call("finish", summary="answered"))
        steps = sum(1 for m in request.messages if m.role == "tool")
        return reply(script[min(steps, len(script) - 1)])


class ScriptedExtractor:
    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, request: ChatRequest) -> ChatResponse:
        self.calls += 1
        args = {
            "name": SKILL,
            "description": "Run the tests and review the diff before finishing.",
            "when": "Before calling finish.",
            "steps": [
                {"tool": "run_tests", "description": "Run the visible tests"},
                {"tool": "git_diff", "description": "Review the change"},
            ],
            "expected_outcome": "The change is verified before finishing.",
        }
        return reply(ToolCallRequest(call_id=f"x{self.calls}", name="propose_skill", arguments=args))


class ScriptedImprover:
    def __init__(self, ask: bool = False) -> None:
        self.calls = 0
        self.ask = ask
        self.seen: list[str] = []

    async def complete(self, request: ChatRequest) -> ChatResponse:
        self.calls += 1
        text = request.messages[-1].content
        self.seen.append(text)

        def current(path: str) -> Any:
            return json.loads(next(x for x in text.splitlines() if x.startswith(f"{path} = ")).split(" = ", 1)[1])

        if self.ask:
            tools = current("/tools")
            ops = [{"op": "replace", "path": "/tools/enabled", "value": [t for t in tools["enabled"] if t != "search"]}]
        elif "Strategy: planning_policy" in text:
            value = current("/instructions/system") + f" {GOOD} {self.calls}"
            ops = [{"op": "replace", "path": "/instructions/system", "value": value}]
        else:
            ops = [{"op": "add", "path": "/instructions/lessons/-", "value": f"{BAD} {self.calls}"}]
        args = {"ops": ops, "description": f"Change {self.calls}", "expected_benefit": "Unverified."}
        return reply(ToolCallRequest(call_id=f"i{self.calls}", name="propose_patch", arguments=args))


@dataclass
class ScriptedGrader:
    lock_hash: str = "sha256:" + "4" * 64
    graded: list[str] = field(default_factory=list)
    checked: list[str] = field(default_factory=list)
    faults: set[str] = field(default_factory=set)

    def check(self, task_ids: Sequence[str]) -> None:
        self.checked += task_ids

    async def grade(self, task: TaskSpec, patch: str) -> GradeReport:
        self.graded.append(task.task_id)
        if task.task_id in self.faults:
            raise SandboxError("grading sandbox unhealthy")
        i = int(task.task_id.rsplit("-", 1)[1])
        ok = "better" in patch or ("skilled" in patch and i % 4 != 3) or ("plain" in patch and i % 2 == 0)
        return GradeReport(
            task.task_id,
            "sha256:" + "5" * 64,
            True,
            hidden=TestSummary(passed=2) if ok else TestSummary(passed=1, failed=1),
            regression=TestSummary(passed=3),
            scan=ScanReport(("answer.txt",), 0, 0, 0),
            outputs={"hidden": "SECRET-HIDDEN-TEST-OUTPUT"},
        )


def study_tasks() -> dict[str, TaskSpec]:
    ranges = toy_tasks()["toy-ranges"]
    names = [f"{kind}-{i}" for kind, n in COUNTS.items() for i in range(n)]
    out = {t: ranges.model_copy(update={"task_id": t}) for t in names}
    for t in names:
        if t.startswith(("sel-", "test-")):  # recognisable wherever it might leak
            out[t] = out[t].model_copy(update={"statement_md": f"{ranges.statement_md}\n{SEALED_MARK} {t}"})
    return out


def study_split(manifest_hash: str) -> PilotSplit:
    ids = {kind: tuple(f"{kind}-{i}" for i in range(n)) for kind, n in COUNTS.items()}
    return PilotSplit(
        name="scripted",
        manifest_hash=manifest_hash,
        train_repositories=("train-repo",),
        test_repositories=("test-repo",),
        selection_repositories=("sel-repo",),
        train=ids["train"],
        trial=ids["trial"],
        selection=ids["sel"],
        test=ids["test"],
    )


def study_config(arm: str, seed: int = 3, **changes: Any) -> ExperimentConfig:
    data = factories.example_experiment(arm).model_dump(mode="json")
    data |= {
        "name": f"{arm.lower()}-s{seed}",
        "seed": seed,
        "schedule": {
            "generations": 2,
            "train_batch": 4,
            "candidates_per_choice": 1,
            "test_checkpoints": [0, 1, 2],
        },
        "budget": {"learning_usd": 5.0, "train_exposures": 40},
        "promotion": data["promotion"] | {"screen_tasks": 3, "bootstrap_resamples": 1000, "confirm_repeats": 1},
    }
    if data["learning"]["selector"]:
        data["learning"]["selector"]["arms"] = ARMS
    for key, value in changes.items():
        data[key] = data[key] | value if isinstance(value, dict) else value
    return ExperimentConfig.model_validate(data)


CONTRASTS = (
    Contrast(contrast_id="B4-B3", treatment="B4", control="B3"),
    Contrast(contrast_id="B4-B2", treatment="B4", control="B2"),
    Contrast(contrast_id="B4-B0", treatment="B4", control="B0"),
    Contrast(contrast_id="B2-B0", treatment="B2", control="B0"),
)


def study_plan(configs: Sequence[ExperimentConfig], split: PilotSplit, name: str = "scripted") -> StudyPlan:
    arms = {c.baseline.value for c in configs}
    return StudyPlan(
        name=name,
        kind="pilot",
        split_digest=split.digest(),
        settings_digest=LearningSettings().digest(),
        runs=tuple(
            PlannedRun(name=c.name, arm=c.baseline.value, seed=c.seed, config_hash=c.content_hash()) for c in configs
        ),
        primary=tuple(c for c in CONTRASTS if {c.treatment, c.control} <= arms),
        analysis=AnalysisPlan(resamples=1000, permutations=1000),
    )


def environment(**changes: Any) -> EnvironmentManifest:
    data = {
        "code_commit": "0" * 40,
        "code_dirty": False,
        "lock_hash": "sha256:" + "1" * 64,
        "benchmark_lock_hash": ScriptedGrader().lock_hash,
        "agent_image_id": "agent",
        "grader_image_id": "grader",
        "model_ids": {"coder": "scripted"},
        "pricing_versions": ("none",),
        "embedder": "hashing",
        "python": "3.13",
        "platform": "test",
    }
    return EnvironmentManifest.model_validate(data | changes)


def model_configs() -> list[ModelConfig]:
    return [load_yaml_contract(p, ModelConfig) for p in sorted((factories.CONFIGS / "models").glob("fake-*.yaml"))]


async def record_experiment(engine: AsyncEngine, name: str = "sample") -> CheckpointResult:
    """One registered experiment with a step and a checkpoint result over one stored sealed run."""
    config = study_config("B0")
    plan = study_plan([config], study_split(config.benchmark.manifest_hash), name)
    log = ExperimentLog(engine, f"{name}.{config.name}")
    await log.open(plan.runs[0], config, plan, environment())

    async def step() -> Step:
        return {"note": "ran"}

    await log.step("g0/first", step)
    artifacts = tracking_store()
    run = sample_trajectory(artifacts, purpose=RunPurpose.TEST_EVAL, task_id="test-0", experiment_id=log.experiment_id)
    await TrajectoryStore(engine, sealed_trajectories).save(run, artifacts.records.values())
    result_id = new_id()
    result = CheckpointResult(
        result_id=result_id,
        experiment_id=log.experiment_id,
        generation=0,
        agent_version_hash=run.agent_version_hash,
        memory_snapshot_id=run.memory_snapshot_id,
        learning_usd=0.0,
        test_usd=run.cost_usd,
        evaluations=(task_evaluation(new_id(), result_id, run, None, None),),
    )
    await log.record(result)
    return result


class Study:
    """The services of one study on one test database. ``manager()`` is a fresh process after a crash."""

    def __init__(self, owner: AsyncEngine, learner: AsyncEngine, evaluator: AsyncEngine, tmp: Path) -> None:
        self.owner, self.learner, self.evaluator, self.tmp = owner, learner, evaluator, tmp
        self.models = {c.workload: c for c in model_configs()}
        self.coder: Any = ScriptedCoder(self.models[Workload.CODER])
        self.extractor: Any = ScriptedExtractor()
        self.improver: Any = ScriptedImprover()
        self.grader = ScriptedGrader()
        self.sandboxes: Any = FakeSandboxFactory(study_tasks()["train-0"].visible_test_command)
        self.memory = memory_store(learner)
        self.ledger = SpendLedger(tmp / "ledger.jsonl", 100.0)
        self.log: list[str] = []
        self.split = study_split(study_config("B0").benchmark.manifest_hash)

    def services(self) -> Services:
        m = self.models

        def metered(provider: Any, workload: Workload) -> MeteredProvider:
            return MeteredProvider(provider, m[workload], self.ledger, workload.value)

        return Services(
            coder=metered(self.coder, Workload.CODER),
            coder_config=m[Workload.CODER],
            extractor=metered(self.extractor, Workload.SKILL_EXTRACTOR),
            extractor_config=m[Workload.SKILL_EXTRACTOR],
            improver=metered(self.improver, Workload.IMPROVER),
            improver_config=m[Workload.IMPROVER],
            sandboxes=self.sandboxes,
            repos=toy_resolver(),
            learner=self.learner,
            evaluator=self.evaluator,
            memory=self.memory,
            grader=self.grader,
            harness_store=HarnessStore.open(self.tmp / "harness"),
            blobs=LocalArtifactStore(self.tmp / "artifacts"),
            redactor=Redactor(()),
            ledger=self.ledger,
        )

    def manager(self, **options: Any) -> ExperimentManager:
        return ExperimentManager(
            self.services(),
            factories.v0_bundle(),
            study_tasks(),
            self.split,
            list(self.models.values()),
            progress=self.log.append,
            **options,
        )

    async def run(self, *configs: ExperimentConfig, **options: Any) -> dict[str, dict[str, Any]]:
        return await self.manager().run(study_plan(configs, self.split), configs, environment(), **options)


async def with_study(pg_db: DbSettings, tmp: Path, body: Callable[[Study], Awaitable[None]]) -> None:
    engines = (
        make_engine(pg_db),
        make_engine(pg_db, assume_role=LEARNER_ROLE),
        make_engine(pg_db, assume_role=EVAL_ROLE),
    )
    try:
        await body(Study(*engines, tmp))
    finally:
        for e in engines:
            await e.dispose()


async def run_fixed_arm(s: Study, arm: str, candidates: int = 1, name: str = "scripted") -> dict[str, Any]:
    """One generation of the A2 ablation: B4's path with every choice made by a fixed selector."""
    data = study_config("B4").model_dump(mode="json")
    data["baseline"] = "ablation"
    data["schedule"] |= {"generations": 1, "test_checkpoints": [0, 1], "candidates_per_choice": candidates}
    data["learning"]["selector"] |= {"algorithm": "fixed_arm", "fixed_arm": arm, "arms": [arm]}
    config = ExperimentConfig.model_validate(data)
    plan = study_plan([study_config("B4")], s.split, name).model_dump(mode="json")
    plan["runs"][0] |= {"arm": "A2", "config_hash": config.content_hash()}
    return await s.manager().run(StudyPlan.model_validate(plan), [config], environment())


async def write_report(db: DbSettings, tmp: Path, experiments: Sequence[str]) -> None:
    """What the operator does after a study: export every run, then write the report."""
    engine = make_engine(db, assume_role=EVAL_ROLE)
    repositories = {t: "test-repo" for t in study_tasks() if t.startswith("test-")}
    blobs = LocalArtifactStore(tmp / "artifacts")
    try:
        roots = [
            await export_experiment(engine, blobs, e, tmp / "exports", Redactor(()), repositories) for e in experiments
        ]
    finally:
        await engine.dispose()
    out = tmp / "reports" / "scripted"
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(analyse([Bundle(r) for r in roots])), encoding="utf-8")
