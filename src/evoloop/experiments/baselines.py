"""Baselines B0, B1 and B2 on a pilot split (M4, ADR-023).

One call to :meth:`BaselineRunner.run` takes a set of experiment configurations, checks that they are fair (they
may differ only in name, baseline, seed and learning flags), and runs each one in its own experiment scope:

1. **Checkpoint 0.** The initial agent (v0 with the config's learning overlay; memory and skills empty) runs every
   test task. Test runs are ``test_eval`` trajectories stored in the sealed schema through the evaluation role.
2. **Generations.** Each generation runs a batch of train tasks (``train`` trajectories, graded by the pilot
   grader; the learner is told only whether the run passed). What happens next depends on the learning flags:

   * B0 learns nothing, so it runs no train tasks at all (they would cost money and change nothing).
   * B1 (reflection + memory): each train run is analyzed (deterministic extractors) and becomes episodic memory.
   * B2 (+ consolidation): also clusters the experiences, consolidates recurring patterns into semantic knowledge,
     and asks the skill extractor to propose a skill for a new pattern. A proposed skill goes on trial: paired
     ``skill_trial`` runs (with and without the skill, same seed and limits) on the split's reserved trial tasks
     (from the train repositories but never run as train tasks, so never part of a skill's evidence), decided by the
     pre-registered :class:`TrialRule`. A validated skill becomes procedural memory and joins the next skill
     snapshot; a rejected one is kept with its trial as evidence.

3. **Checkpoints.** At every generation listed in ``schedule.test_checkpoints`` the current agent (frozen memory
   snapshot, frozen skill snapshot) runs every test task again.

Leakage controls: train and test tasks come from disjoint repositories (the pilot split); test runs are stored in
the sealed schema; test-phase retrievals are logged with a hashed query; the learner never sees a grade report.
Memory, experiences, clusters and skills are scoped to the experiment, so configurations never learn from each
other. Every real-provider call goes through the spend ledger (wrap providers in ``MeteredProvider``).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import yaml
from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.analysis.analyzer import Analyzer
from evoloop.analysis.store import CLUSTER_THRESHOLD, ExperienceStore, Pattern
from evoloop.contracts.base import canonical_json, sha256_hex
from evoloop.contracts.benchmark import BenchmarkManifest
from evoloop.contracts.enums import MemoryType, RunOutcome, RunPurpose, SkillValidationStatus, Workload
from evoloop.contracts.events import SkillInvoked
from evoloop.contracts.experiment import ExperimentConfig
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.ids import new_id
from evoloop.contracts.model import ModelConfig
from evoloop.contracts.protocols import ArtifactStore, MemoryView, ModelProvider
from evoloop.contracts.skill import Skill, SkillLibrary, SkillTrial, TrialPair, TrialRule, decide_trial
from evoloop.contracts.task import TaskSpec
from evoloop.contracts.trajectory import Trajectory
from evoloop.experiments.fairness import check_fairness
from evoloop.experiments.overlay import OverlaySettings, learning_harness
from evoloop.memory.consolidation import Consolidator
from evoloop.memory.skill_extraction import SkillExtractor
from evoloop.memory.skills import SkillStore
from evoloop.memory.store import MemoryStore, SnapshotMemoryView
from evoloop.registry.store import PostgresRegistry
from evoloop.runtime.loop import AgentLoop
from evoloop.runtime.memory_view import EmptyMemoryView
from evoloop.runtime.redaction import Redactor
from evoloop.runtime.repos import LocalRepoResolver
from evoloop.runtime.sandbox.base import SandboxError, SandboxFactory
from evoloop.runtime.spend import SpendLedger
from evoloop.trajectory.sinks import TrajectoryHeader, assemble_trajectory
from evoloop.trajectory.store import TrackingArtifactStore, TrajectoryStore

RUN_OVERSHOOT_USD = 0.01
"""Slack over ``limits.max_usd``: the per-run guard stops a run after the call that crosses its limit."""
MAX_EXAMPLES = 3


class ExperimentError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------- split and settings


@dataclass(frozen=True)
class PilotSplit:
    """A repository-disjoint train/test split of a pilot benchmark, with some train-repository tasks reserved for
    skill trials. M4 has no selection split: nothing is promoted, so nothing is selected.

    Trial tasks are never train tasks, so a skill is always tried on tasks outside the evidence it was built from.
    """

    name: str
    manifest_hash: str
    train_repositories: tuple[str, ...]
    test_repositories: tuple[str, ...]
    train: tuple[str, ...]
    test: tuple[str, ...]
    trial: tuple[str, ...] = ()

    @classmethod
    def load(cls, path: Path, manifest: BenchmarkManifest) -> PilotSplit:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if raw.get("manifest_hash") != manifest.content_hash():
            raise ExperimentError(f"split {path} is for manifest {raw.get('manifest_hash')}, not this benchmark")
        train_repos = tuple(sorted(raw["train_repositories"]))
        test_repos = tuple(sorted(raw["test_repositories"]))
        if set(train_repos) & set(test_repos):
            raise ExperimentError("train and test repositories overlap")
        known = {t.repository.name for t in manifest.tasks}
        unknown = (set(train_repos) | set(test_repos)) - known
        if unknown:
            raise ExperimentError(f"split names repositories not in the benchmark: {sorted(unknown)}")
        tasks = sorted(manifest.tasks, key=lambda t: t.task_id)
        trial = tuple(sorted(raw.get("trial_tasks") or ()))
        in_train_repos = [t.task_id for t in tasks if t.repository.name in train_repos]
        stray = set(trial) - set(in_train_repos)
        if stray:
            raise ExperimentError(f"trial tasks must come from the train repositories: {sorted(stray)}")
        return cls(
            name=str(raw["name"]),
            manifest_hash=manifest.content_hash(),
            train_repositories=train_repos,
            test_repositories=test_repos,
            train=tuple(t for t in in_train_repos if t not in trial),
            test=tuple(t.task_id for t in tasks if t.repository.name in test_repos),
            trial=trial,
        )

    def digest(self) -> str:
        return "sha256:" + sha256_hex(
            canonical_json([self.name, self.manifest_hash, self.train_repositories, self.test_repositories, self.trial])
        )


@dataclass(frozen=True)
class LearningSettings:
    """Pre-registered learning parameters of the pilot (hashed into the results)."""

    overlay: OverlaySettings = field(default_factory=OverlaySettings)
    cluster_threshold: float = CLUSTER_THRESHOLD
    min_members: int = 2
    min_tasks: int = 2
    skills_per_generation: int = 1
    trial_rule: TrialRule = field(default_factory=TrialRule)

    def digest(self) -> str:
        data = {
            "overlay": vars(self.overlay),
            "cluster_threshold": self.cluster_threshold,
            "min_members": self.min_members,
            "min_tasks": self.min_tasks,
            "skills_per_generation": self.skills_per_generation,
            "trial_rule": self.trial_rule.model_dump(mode="json"),
        }
        return "sha256:" + sha256_hex(canonical_json(data))


# ---------------------------------------------------------------------------------------------- services


class Grader(Protocol):
    """Evaluation-plane grading of a final patch. Raises ``SandboxError`` on an environment fault."""

    async def passed(self, task: TaskSpec, patch: str) -> bool: ...


@dataclass
class Services:
    coder: ModelProvider
    coder_config: ModelConfig
    extractor: ModelProvider
    extractor_config: ModelConfig
    sandboxes: SandboxFactory
    repos: LocalRepoResolver
    learner: AsyncEngine
    """Connected as the learner role: core trajectories, experiences, memory, skills, registry."""
    memory: MemoryStore
    sealed_runs: TrajectoryStore
    """Sealed-schema store, connected as the evaluation role (test runs)."""
    grader: Grader
    blobs: ArtifactStore
    redactor: Redactor
    ledger: SpendLedger | None = None
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)


# ---------------------------------------------------------------------------------------------- results


@dataclass
class RunRecord:
    task_id: str
    trajectory_id: str
    outcome: str
    passed: bool | None
    """None: the grader hit an environment fault (never counted as a failure)."""
    cost_usd: float


@dataclass
class Checkpoint:
    generation: int
    agent_version: str
    memory_snapshot_id: str | None
    skill_snapshot_id: str | None
    runs: list[RunRecord] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        graded = [r for r in self.runs if r.passed is not None]
        return {
            "generation": self.generation,
            "agent_version": self.agent_version,
            "memory_snapshot_id": self.memory_snapshot_id,
            "skill_snapshot_id": self.skill_snapshot_id,
            "runs": len(self.runs),
            "graded": len(graded),
            "passed": sum(1 for r in graded if r.passed),
            "pass_rate": None if not graded else round(sum(1 for r in graded if r.passed) / len(graded), 4),
            "env_errors": sum(1 for r in self.runs if r.outcome == RunOutcome.ENV_ERROR.value),
            "cost_usd": round(sum(r.cost_usd for r in self.runs), 6),
            "tasks": {r.task_id: r.passed for r in self.runs},
        }


@dataclass
class SkillRecord:
    skill_id: str
    name: str
    cluster_id: str
    decision: str
    paired_diff: float
    reason: str
    trial_id: str


@dataclass
class ConfigResult:
    config: ExperimentConfig
    experiment_id: str
    checkpoints: list[Checkpoint] = field(default_factory=list)
    train_runs: list[RunRecord] = field(default_factory=list)
    trial_runs: list[RunRecord] = field(default_factory=list)
    skills: list[SkillRecord] = field(default_factory=list)
    extraction_rejections: list[str] = field(default_factory=list)
    memory_items: dict[str, int] = field(default_factory=dict)
    agent_versions: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        all_runs = self.train_runs + self.trial_runs + [r for c in self.checkpoints for r in c.runs]
        train_graded = [r for r in self.train_runs if r.passed is not None]
        return {
            "experiment_id": self.experiment_id,
            "name": self.config.name,
            "baseline": self.config.baseline.value,
            "config_hash": self.config.content_hash(),
            "learning": self.config.learning.model_dump(mode="json"),
            "checkpoints": [c.summary() for c in self.checkpoints],
            "train": {
                "runs": len(self.train_runs),
                "graded": len(train_graded),
                "passed": sum(1 for r in train_graded if r.passed),
            },
            "skill_trial_runs": len(self.trial_runs),
            "skills": [vars(s) for s in self.skills],
            "extraction_rejections": self.extraction_rejections,
            "memory_items": self.memory_items,
            "agent_versions": self.agent_versions,
            "runs": len(all_runs),
            "cost_usd": round(sum(r.cost_usd for r in all_runs), 6),
        }


# ---------------------------------------------------------------------------------------------- runner


def check_configs(
    configs: Sequence[ExperimentConfig],
    v0: HarnessBundle,
    split: PilotSplit,
    model_configs: Iterable[ModelConfig],
    coder_config: ModelConfig,
    extractor_config: ModelConfig,
) -> None:
    """Every check that can fail before anything runs or is spent."""
    if not configs:
        raise ExperimentError("no experiment configurations")
    check_fairness(configs)
    cfg = configs[0]
    if cfg.initial_agent_version != v0.content_hash():
        raise ExperimentError("initial_agent_version is not the given v0 harness")
    if cfg.benchmark.manifest_hash != split.manifest_hash:
        raise ExperimentError("the configs and the split name different benchmark manifests")
    known = {c.content_hash() for c in model_configs}
    unknown = [h for h in cfg.models.values() if h not in known]
    if unknown:
        raise ExperimentError(f"model configs not loaded: {unknown}")
    if cfg.models[Workload.CODER] != coder_config.content_hash():
        raise ExperimentError("the coder provider's model config is not the one the configs bind")
    if cfg.models[Workload.SKILL_EXTRACTOR] != extractor_config.content_hash():
        raise ExperimentError("the skill extractor's model config is not the one the configs bind")
    if any(c.learning.evolution for c in configs):
        raise ExperimentError("the M4 runner covers B0-B2 (no evolution)")


@dataclass
class _Agent:
    """The current state of one configuration's agent."""

    harness: HarnessBundle
    library: SkillLibrary | None = None
    memory_snapshot_id: str | None = None
    attempted_clusters: set[str] = field(default_factory=set)


class BaselineRunner:
    def __init__(
        self,
        services: Services,
        v0: HarnessBundle,
        tasks: dict[str, TaskSpec],
        split: PilotSplit,
        model_configs: Sequence[ModelConfig],
        settings: LearningSettings | None = None,
        *,
        id_factory: Callable[[], str] = new_id,
        progress: Callable[[str], None] = lambda _: None,
    ) -> None:
        missing = [t for t in (*split.train, *split.trial, *split.test) if t not in tasks]
        if missing:
            raise ExperimentError(f"tasks missing from the task file: {missing}")
        self.s = services
        self.v0 = v0
        self.tasks = tasks
        self.split = split
        self.model_configs = {c.content_hash(): c for c in model_configs}
        self.settings = settings or LearningSettings()
        self._new_id = id_factory
        self._progress = progress
        self.registry = PostgresRegistry(services.learner)
        self.trajectories = TrajectoryStore(services.learner)
        self.experiences = ExperienceStore(services.learner)
        self.skill_store = SkillStore(services.learner)
        self.analyzer = Analyzer(artifacts=services.blobs)

    def preflight(self, configs: Sequence[ExperimentConfig]) -> None:
        check_configs(
            configs, self.v0, self.split, self.model_configs.values(), self.s.coder_config, self.s.extractor_config
        )

    async def run(self, configs: Sequence[ExperimentConfig], run_tag: str) -> list[ConfigResult]:
        self.preflight(configs)
        await self.registry.register(self.v0, origin="manual")
        for config in self.model_configs.values():
            await self.registry.register_model_config(config)
        results = []
        for cfg in configs:
            self._progress(f"== {cfg.name} ({cfg.baseline.value})")
            results.append(await self._run_config(cfg, f"{cfg.name}.{run_tag}"))
        return results

    # ------------------------------------------------------------------ one configuration

    async def _run_config(self, cfg: ExperimentConfig, experiment_id: str) -> ConfigResult:
        result = ConfigResult(cfg, experiment_id)
        agent = _Agent(await self._harness(cfg, None, 0, result))
        if cfg.learning.memory:
            agent.memory_snapshot_id = await self._memory_snapshot(cfg, experiment_id)
        exposures = 0
        for generation in range(cfg.schedule.generations + 1):
            if generation > 0 and cfg.learning.memory:
                batch = self._batch(cfg, generation)
                batch = batch[: max(0, cfg.budget.train_exposures - exposures)]
                exposures += len(batch)
                for task_id in batch:
                    record, trajectory = await self._train_run(cfg, experiment_id, agent, task_id)
                    result.train_runs.append(record)
                    await self._learn_from(cfg, experiment_id, trajectory, record.passed)
                if cfg.learning.consolidation:
                    exposures += await self._consolidate(cfg, experiment_id, agent, generation, result, exposures)
                agent.memory_snapshot_id = await self._memory_snapshot(cfg, experiment_id)
            if generation in cfg.schedule.test_checkpoints:
                result.checkpoints.append(await self._checkpoint(cfg, experiment_id, agent, generation))
        result.memory_items = await self._memory_counts(agent.memory_snapshot_id)
        return result

    def _batch(self, cfg: ExperimentConfig, generation: int) -> list[str]:
        train = list(self.split.train)
        start = (generation - 1) * cfg.schedule.train_batch
        return [train[(start + i) % len(train)] for i in range(min(cfg.schedule.train_batch, len(train)))]

    async def _harness(
        self, cfg: ExperimentConfig, library: SkillLibrary | None, generation: int, result: ConfigResult
    ) -> HarnessBundle:
        snapshot_id = None if library is None else library.snapshot_id
        harness = learning_harness(self.v0, cfg.learning, snapshot_id, self.settings.overlay)
        if harness != self.v0:
            await self.registry.register(
                harness, self.v0.content_hash(), origin="overlay", relation="overlay", generation=generation
            )
        if harness.content_hash() not in result.agent_versions:
            result.agent_versions.append(harness.content_hash())
        return harness

    async def _memory_snapshot(self, cfg: ExperimentConfig, experiment_id: str) -> str:
        types = [MemoryType.EPISODIC]
        if cfg.learning.consolidation:
            types += [MemoryType.SEMANTIC, MemoryType.PROCEDURAL]
        return (await self.s.memory.snapshot(types, scope=experiment_id)).snapshot_id

    async def _memory_counts(self, snapshot_id: str | None) -> dict[str, int]:
        if snapshot_id is None:
            return {}
        snap = await self.s.memory.get_snapshot(snapshot_id)
        counts: Counter[str] = Counter()
        for item_id, _ in snap.item_versions:
            counts[(await self.s.memory.get(item_id)).memory_type] += 1
        return dict(sorted(counts.items()))

    def _view(self, agent: _Agent, *, conceal: bool) -> MemoryView:
        if agent.memory_snapshot_id is None:
            return EmptyMemoryView()
        return SnapshotMemoryView(self.s.memory, agent.memory_snapshot_id, conceal_query=conceal)

    # ------------------------------------------------------------------ runs

    async def _execute(
        self,
        cfg: ExperimentConfig,
        experiment_id: str,
        task: TaskSpec,
        harness: HarnessBundle,
        view: MemoryView,
        library: SkillLibrary | None,
        purpose: RunPurpose,
        store: TrajectoryStore,
    ) -> tuple[Trajectory, str]:
        if self.s.ledger is not None:
            self.s.ledger.ensure_room(cfg.limits.max_usd + RUN_OVERSHOOT_USD)
        header = TrajectoryHeader(
            task_id=task.task_id,
            agent_version_hash=harness.content_hash(),
            model_config_hashes={Workload.CODER: self.s.coder_config.content_hash()},
            purpose=purpose,
            seed=cfg.seed,
            repository=task.repository,
            limits=cfg.limits,
            memory_snapshot_id=view.snapshot_id,
            experiment_id=experiment_id,
        )
        artifacts = TrackingArtifactStore(self.s.blobs)
        loop = AgentLoop(self.s.coder, self.s.coder_config, self.s.sandboxes, self.s.repos, artifacts, self.s.redactor)
        sink = store.sink(header, artifacts)
        result, info = await loop.run_detailed(task, harness, view, cfg.limits, sink, cfg.seed, library)
        trajectory = assemble_trajectory(
            header,
            list(sink.events),
            result,
            started_at=sink.started_at,
            ended_at=info.ended_at or self.s.clock(),
            sandbox_image_id=info.sandbox_image_id,
            sandbox_ms=info.sandbox_ms,
        )
        await store.finalize(trajectory, artifacts.records.values())
        patch = artifacts.get(result.final_patch_ref).decode("utf-8") if result.final_patch_ref else ""
        return trajectory, patch

    async def _grade(self, task: TaskSpec, trajectory: Trajectory, patch: str) -> bool | None:
        if trajectory.outcome is RunOutcome.ENV_ERROR:
            return None
        try:
            return await self.s.grader.passed(task, patch)
        except SandboxError as exc:
            self._progress(f"   grading {task.task_id} hit an environment fault: {exc}")
            return None

    async def _graded_run(
        self,
        cfg: ExperimentConfig,
        experiment_id: str,
        task_id: str,
        harness: HarnessBundle,
        view: MemoryView,
        library: SkillLibrary | None,
        purpose: RunPurpose,
        store: TrajectoryStore,
    ) -> tuple[RunRecord, Trajectory]:
        task = self.tasks[task_id]
        trajectory, patch = await self._execute(cfg, experiment_id, task, harness, view, library, purpose, store)
        passed = await self._grade(task, trajectory, patch)
        mark = {True: "pass", False: "fail", None: "ungraded"}[passed]
        self._progress(f"   {purpose.value:<11} {task_id:<32} {trajectory.outcome} {mark} ${trajectory.cost_usd:.4f}")
        record = RunRecord(task_id, trajectory.trajectory_id, str(trajectory.outcome), passed, trajectory.cost_usd)
        return record, trajectory

    async def _train_run(
        self, cfg: ExperimentConfig, experiment_id: str, agent: _Agent, task_id: str
    ) -> tuple[RunRecord, Trajectory]:
        view = self._view(agent, conceal=False)
        return await self._graded_run(
            cfg, experiment_id, task_id, agent.harness, view, agent.library, RunPurpose.TRAIN, self.trajectories
        )

    async def _checkpoint(
        self, cfg: ExperimentConfig, experiment_id: str, agent: _Agent, generation: int
    ) -> Checkpoint:
        cp = Checkpoint(
            generation,
            agent.harness.content_hash(),
            agent.memory_snapshot_id,
            None if agent.library is None else agent.library.snapshot_id,
        )
        view = self._view(agent, conceal=True)
        for task_id in self.split.test:
            record, _ = await self._graded_run(
                cfg,
                experiment_id,
                task_id,
                agent.harness,
                view,
                agent.library,
                RunPurpose.TEST_EVAL,
                self.s.sealed_runs,
            )
            cp.runs.append(record)
        return cp

    # ------------------------------------------------------------------ learning

    async def _learn_from(
        self, cfg: ExperimentConfig, experiment_id: str, trajectory: Trajectory, passed: bool | None
    ) -> None:
        report = await self.analyzer.report(trajectory, passed, self.tasks[trajectory.task_id].tags)
        await self.experiences.record(report)
        await Consolidator(self.s.memory, scope=experiment_id).episodic(trajectory, report.experiences, passed)

    async def _consolidate(
        self,
        cfg: ExperimentConfig,
        experiment_id: str,
        agent: _Agent,
        generation: int,
        result: ConfigResult,
        exposures: int,
    ) -> int:
        """Patterns to semantic knowledge, then skills for new patterns. Returns the skill-trial runs made."""
        st = self.settings
        await self.experiences.cluster(self.s.memory.embedder, st.cluster_threshold, scope=experiment_id)
        patterns = await self.experiences.patterns(st.min_members, st.min_tasks, scope=experiment_id)
        await Consolidator(self.s.memory, scope=experiment_id).semantic(patterns)
        fresh = [
            p for p in sorted(patterns, key=lambda p: p.cluster_id) if p.cluster_id not in agent.attempted_clusters
        ]
        trial_runs = 0
        changed = False
        for pattern in fresh[: st.skills_per_generation]:
            agent.attempted_clusters.add(pattern.cluster_id)
            budget = cfg.budget.train_exposures - exposures - trial_runs
            made, validated = await self._skill_for(cfg, experiment_id, agent, pattern, result, budget)
            trial_runs += made
            changed = changed or validated
        if changed:
            agent.library = await self.skill_store.snapshot(scope=experiment_id)
            agent.harness = await self._harness(cfg, agent.library, generation, result)
        return trial_runs

    async def _skill_for(
        self,
        cfg: ExperimentConfig,
        experiment_id: str,
        agent: _Agent,
        pattern: Pattern,
        result: ConfigResult,
        budget: int,
    ) -> tuple[int, bool]:
        examples = [await self.trajectories.get(t) for t in pattern.trajectory_ids[:MAX_EXAMPLES]]
        extractor = SkillExtractor(self.s.extractor, self.s.extractor_config, id_factory=self._new_id)
        outcome = await extractor.propose(pattern, examples)
        if outcome.skill is None:
            result.extraction_rejections.append(f"{pattern.cluster_id}: {outcome.rejected}")
            self._progress(f"   skill for {pattern.cluster_id} not proposed: {outcome.rejected}")
            return 0, False
        created_by = f"skill-extractor:{outcome.model_config_hash}"
        skill = await self.skill_store.propose(outcome.skill, created_by, scope=experiment_id)
        await self.skill_store.start_trial(skill.skill_id)
        skill = await self.skill_store.get(skill.skill_id)
        rule = self.settings.trial_rule
        candidates = [t for t in self.split.trial if t not in set(pattern.task_ids)]
        tasks = candidates[: min(rule.min_pairs, max(0, budget // 2))]
        pairs = [await self._trial_pair(cfg, experiment_id, agent, skill, t, result) for t in tasks]
        kept = tuple(p for p in pairs if p is not None)
        decision, diff, reason = decide_trial(rule, kept)
        trial = SkillTrial(
            trial_id=self._new_id(),
            skill_id=skill.skill_id,
            skill_version=skill.version,
            rule=rule,
            pairs=kept,
            paired_diff=diff,
            regressions=sum(p.without_passed and not p.with_passed for p in kept),
            invocations=sum(p.invoked for p in kept),
            decision=decision,
            reason=reason,
        )
        decided = await self.skill_store.record_trial(trial)
        result.skills.append(
            SkillRecord(skill.skill_id, skill.name, pattern.cluster_id, decision.value, diff, reason, trial.trial_id)
        )
        self._progress(f"   skill {skill.name}: {decision.value} ({reason})")
        validated = decision is SkillValidationStatus.VALIDATED
        if validated:
            await Consolidator(self.s.memory, scope=experiment_id).procedural(decided, trial)
        return 2 * len(tasks), validated

    async def _trial_pair(
        self,
        cfg: ExperimentConfig,
        experiment_id: str,
        agent: _Agent,
        skill: Skill,
        task_id: str,
        result: ConfigResult,
    ) -> TrialPair | None:
        current = () if agent.library is None else agent.library.skills
        trial_library = SkillLibrary(
            snapshot_id=f"trial:{skill.skill_id}", skills=(*current, skill), trial_of=skill.skill_id
        )
        with_harness = await self._harness(cfg, trial_library, 0, result)
        view = self._view(agent, conceal=False)
        purpose = RunPurpose.SKILL_TRIAL
        with_run, with_traj = await self._graded_run(
            cfg, experiment_id, task_id, with_harness, view, trial_library, purpose, self.trajectories
        )
        without_run, _ = await self._graded_run(
            cfg, experiment_id, task_id, agent.harness, view, agent.library, purpose, self.trajectories
        )
        result.trial_runs += [with_run, without_run]
        if with_run.passed is None or without_run.passed is None:
            return None  # an environment fault says nothing about the skill
        invoked = any(isinstance(e, SkillInvoked) and e.skill_id == skill.skill_id for e in with_traj.events)
        return TrialPair(
            task_id=task_id,
            with_trajectory_id=with_run.trajectory_id,
            without_trajectory_id=without_run.trajectory_id,
            with_passed=with_run.passed,
            without_passed=without_run.passed,
            invoked=invoked,
        )


def results_document(
    results: Sequence[ConfigResult],
    split: PilotSplit,
    settings: LearningSettings,
    environment: dict[str, Any],
) -> dict[str, Any]:
    """Everything needed to interpret and reproduce a run: configs, split, settings, environment and results."""
    return {
        "schema_version": "baseline-results/1",
        "split": {
            "name": split.name,
            "digest": split.digest(),
            "manifest_hash": split.manifest_hash,
            "train": list(split.train),
            "test": list(split.test),
            "trial": list(split.trial),
        },
        "learning_settings": settings.digest(),
        "trial_rule": settings.trial_rule.model_dump(mode="json"),
        "trial_rule_hash": settings.trial_rule.content_hash(),
        "environment": environment,
        "configs": [r.summary() for r in results],
    }
