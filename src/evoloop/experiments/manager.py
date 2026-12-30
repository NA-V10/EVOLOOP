"""The experiment manager: runs whole learning generations for B0 to B4 and the ablations (ADR-027).

One generation (architecture.md section 5); a configuration's learning flags switch steps off:

1. a batch of train tasks runs with the current agent; the learner is told only pass or fail;
2. each run is analysed and becomes episodic memory; recurring patterns become semantic knowledge (B2 and later);
3. a new pattern may yield a skill, which is adopted only if its paired trial validates it (B2 and later);
4. the meta-policy chooses a strategy, the improver proposes candidates for it, and each valid candidate is
   evaluated against the active version on the selection split and promoted or rejected (B3, B4);
5. the choice's verified reward updates the policy (for B3 the uniform selector ignores it);
6. at a pre-registered checkpoint the current agent runs the test split. The learner never sees the result.

B3 and B4 take exactly the same path; only their ``SelectorConfig`` differs.

**Budget.** A generation starts only while the configuration's learning cost, read from the spend ledger, is below
``budget.learning_usd``, so a run can exceed it by at most one generation. After that the agent stays as it is and
the remaining checkpoints reuse its last test runs. Test runs are measurement and never count as learning cost.

**Interruptions.** Every step is journaled (:mod:`evoloop.experiments.journal`): a crash, an outage
(:mod:`evoloop.runtime.outage`), an exhausted budget or a candidate waiting for a human decision stops the run, and
running it again continues where it stopped.
"""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final

from pydantic import TypeAdapter

from evoloop.analysis.analyzer import Analyzer
from evoloop.analysis.store import ExperienceStore, Pattern
from evoloop.contracts.enums import (
    Attribution,
    CandidateStatus,
    FailureCategory,
    MemoryType,
    RunOutcome,
    RunPurpose,
    SkillValidationStatus,
    Workload,
)
from evoloop.contracts.evaluation import TaskEvaluation
from evoloop.contracts.events import SkillInvoked
from evoloop.contracts.experiment import ExperimentConfig
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.ids import new_id
from evoloop.contracts.model import ModelConfig
from evoloop.contracts.protocols import MemoryView
from evoloop.contracts.skill import SkillLibrary, SkillTrial, TrialPair, decide_trial
from evoloop.contracts.study import CheckpointResult, EnvironmentManifest, StudyPlan
from evoloop.contracts.task import TaskSpec
from evoloop.contracts.trajectory import Trajectory
from evoloop.evaluation.engine import EvaluationServices, PairedEvaluator, evidence_bytes, task_evaluation
from evoloop.evaluation.reward_store import RewardIssuer
from evoloop.evaluation.sealed.grading import GradeReport
from evoloop.evaluation.sealed.pilot import sealed_trajectory_store
from evoloop.evolution.archive import ArchiveError, CandidateArchive
from evoloop.evolution.generator import CandidateGenerator, GenerationOutcome, evidence_from
from evoloop.experiments.journal import COMPLETED, ExperimentLog, Step
from evoloop.experiments.overlay import learning_harness, with_skills
from evoloop.experiments.setup import (
    RUN_OVERSHOOT_USD,
    ExperimentError,
    LearningSettings,
    PilotSplit,
    Services,
    check_configs,
)
from evoloop.memory.consolidation import Consolidator
from evoloop.memory.skill_extraction import SkillExtractor
from evoloop.memory.skills import SkillStore
from evoloop.memory.store import SnapshotMemoryView
from evoloop.meta.features import build_context
from evoloop.meta.history import ImprovementHistory
from evoloop.meta.policy import PolicyStore
from evoloop.registry.store import PostgresRegistry
from evoloop.runtime.loop import AgentLoop
from evoloop.runtime.memory_view import EmptyMemoryView
from evoloop.runtime.outage import OutageBreaker
from evoloop.runtime.sandbox.base import SandboxError
from evoloop.runtime.spend import spending_on
from evoloop.trajectory.sinks import TrajectoryHeader, assemble_trajectory
from evoloop.trajectory.store import TrackingArtifactStore, TrajectoryStore

AGENT_NAME: Final = "evoloop"
MAX_EXAMPLES: Final = 3
FAULT_RERUNS: Final = 2
"""A train or test run that hits an environment fault is repeated this often (methodology section 5)."""
TEST_PHASE: Final = "test"
COST_SLACK: Final = 1e-6
_OUTCOME: Final = TypeAdapter(GenerationOutcome)


class ApprovalRequiredError(RuntimeError):
    """A high-risk candidate waits for a human. Decide it (``evoloop candidates approve|deny``), then run again."""

    def __init__(self, experiment_id: str, candidate_ids: Sequence[str]) -> None:
        self.experiment_id = experiment_id
        self.candidate_ids = tuple(candidate_ids)
        super().__init__(f"{experiment_id}: candidates awaiting a human decision: {', '.join(candidate_ids)}")


def experiment_id_of(plan: StudyPlan, run_name: str) -> str:
    return f"{plan.name}.{run_name}"


@dataclass
class _Agent:
    """The current state of one configuration's agent."""

    harness: HarnessBundle
    library: SkillLibrary | None = None
    memory_snapshot_id: str | None = None

    @property
    def state(self) -> tuple[str, str | None, str | None]:
        return self.harness.content_hash(), self.memory_snapshot_id, self.harness.skills.snapshot_id


class ExperimentManager:
    def __init__(
        self,
        services: Services,
        v0: HarnessBundle,
        tasks: dict[str, TaskSpec],
        split: PilotSplit,
        model_configs: Sequence[ModelConfig],
        settings: LearningSettings | None = None,
        *,
        outage_limit: int = 3,
        progress: Callable[[str], None] = lambda _: None,
    ) -> None:
        missing = [t for t in (*split.train, *split.trial, *split.selection, *split.test) if t not in tasks]
        if missing:
            raise ExperimentError(f"tasks missing from the task file: {missing}")
        self.s = services
        self.v0 = v0
        self.tasks = tasks
        self.split = split
        self.model_configs = list(model_configs)
        self.settings = settings or LearningSettings()
        self._outage_limit = outage_limit
        self._progress = progress
        self.sealed = sealed_trajectory_store(services.evaluator)

    # ------------------------------------------------------------------ before anything runs

    def preflight(self, plan: StudyPlan, configs: Sequence[ExperimentConfig]) -> None:
        """Every check that can fail without running or spending anything. ``configs`` is the whole study."""
        s = self.s
        check_configs(
            configs,
            self.v0,
            self.split,
            self.model_configs,
            (s.coder_config, s.extractor_config, s.improver_config),
        )
        planned = {r.name: r for r in plan.runs}
        if set(planned) != {c.name for c in configs}:
            raise ExperimentError("the study plan and the given configurations name different runs")
        for c in configs:
            run = planned[c.name]
            if run.config_hash != c.content_hash() or run.seed != c.seed:
                raise ExperimentError(f"{c.name} is not the configuration the study plan froze")
            if c.baseline.value.startswith("B") and run.arm != c.baseline.value:
                raise ExperimentError(f"{c.name} is a {c.baseline.value} run planned as {run.arm}")
        if plan.split_digest != self.split.digest():
            raise ExperimentError("the study plan froze another task split")
        if plan.settings_digest != self.settings.digest():
            raise ExperimentError("the study plan froze other learning settings")
        s.grader.check([*self.split.train, *self.split.trial, *self.split.selection, *self.split.test])

    async def run(
        self,
        plan: StudyPlan,
        configs: Sequence[ExperimentConfig],
        environment: EnvironmentManifest,
        *,
        only: Sequence[str] | None = None,
        accept_changes: str | None = None,
    ) -> dict[str, Step]:
        """Run (or resume) the study's experiments in plan order; ``only`` limits it to some of them. Returns each
        experiment's completion record."""
        self.preflight(plan, configs)
        unknown = set(only or ()) - {c.name for c in configs}
        if unknown:
            raise ExperimentError(f"not in the study plan: {sorted(unknown)}")
        registry = PostgresRegistry(self.s.learner)
        await registry.register(self.v0, origin="manual")
        for config in self.model_configs:
            await registry.register_model_config(config)
        by_name = {c.name: c for c in configs}
        done: dict[str, Step] = {}
        for run in plan.runs:
            if only is not None and run.name not in only:
                continue
            experiment_id = experiment_id_of(plan, run.name)
            log = ExperimentLog(self.s.evaluator, experiment_id)
            async with log.lock():
                await log.open(run, by_name[run.name], plan, environment, accept_changes=accept_changes)
                if not log.completed:
                    self._progress(f"== {experiment_id} ({run.arm}, seed {run.seed})")
                    await _Experiment(self, by_name[run.name], log).run()
                done[experiment_id] = log.steps[COMPLETED]
        return done


class _Experiment:
    """One learning run. Every ``_step`` is journaled; code outside steps only reads or recomputes."""

    def __init__(self, manager: ExperimentManager, cfg: ExperimentConfig, log: ExperimentLog) -> None:
        self.m = manager
        self.s = s = manager.s
        self.cfg = cfg
        self.log = log
        self.id = log.experiment_id
        self.g = 0
        self.settings = manager.settings
        self._progress = manager._progress
        breaker = OutageBreaker(manager._outage_limit)
        self.coder = breaker.provider(s.coder)
        self.sandboxes = breaker.sandboxes(s.sandboxes)
        self.breaker = breaker
        self.registry = PostgresRegistry(s.learner)
        self.gate = PostgresRegistry(s.evaluator)
        self.trajectories = TrajectoryStore(s.learner)
        self.experiences = ExperienceStore(s.learner)
        self.skills = SkillStore(s.learner)
        self.policies = PolicyStore(s.learner, s.blobs)
        self.history = ImprovementHistory(s.learner)
        self.archive = CandidateArchive(s.learner, s.harness_store)
        self.consolidator = Consolidator(s.memory, scope=self.id)
        self.agent = _Agent(learning_harness(manager.v0, cfg.learning, settings=self.settings.overlay))
        self.agent_id = ""
        self.exposures = 0
        self.attempted: set[str] = set()

    # ------------------------------------------------------------------ plumbing

    async def _step(self, key: str, run: Callable[[], Awaitable[Step]], phase: str | None = None) -> Step:
        """``g<generation>/<key>``, journaled; its model calls are charged to ``phase``."""
        full = f"g{self.g}/{key}"
        with spending_on(self._tag(phase or key)):
            return await self.log.step(full, run)

    def _tag(self, phase: str) -> str:
        return f"{self.id}/g{self.g}/{phase}"

    def _uuid(self, *parts: object) -> str:
        """The same id every time for the same place in the experiment, so a repeated step finds its own work."""
        return str(uuid.uuid5(uuid.NAMESPACE_URL, "/".join(str(p) for p in (self.id, f"g{self.g}", *parts))))

    def learning_usd(self) -> float:
        spent = self.s.ledger.spent_on(f"{self.id}/")
        return sum(v for tag, v in spent.items() if not tag.endswith(f"/{TEST_PHASE}"))

    def _view(self, *, conceal: bool) -> MemoryView:
        if self.agent.memory_snapshot_id is None:
            return EmptyMemoryView()
        return SnapshotMemoryView(self.s.memory, self.agent.memory_snapshot_id, conceal_query=conceal)

    # ------------------------------------------------------------------ the experiment

    async def run(self) -> None:
        cfg = self.cfg
        if self.agent.harness != self.m.v0:
            await self.registry.register(
                self.agent.harness, self.m.v0.content_hash(), origin="overlay", relation="overlay"
            )
        if cfg.learning.evolution:
            await self._start_evolution()
        if cfg.learning.memory:
            await self._snapshot_memory()
        await self._checkpoint()
        for generation in range(1, cfg.schedule.generations + 1):
            self.g = generation
            if cfg.learning.memory and (await self._step("start", self._start))["learn"]:
                await self._learn()
            await self._checkpoint()
        await self.log.step(COMPLETED, self._complete)

    async def _start(self) -> Step:
        spent, limit = self.learning_usd(), self.cfg.budget
        why = None
        if spent >= limit.learning_usd:
            why = f"learning budget spent (${spent:.4f} of ${limit.learning_usd:.4f})"
        elif self.exposures >= limit.train_exposures:
            why = f"train exposures used ({self.exposures})"
        self._progress(f"-- generation {self.g}" + (f": no more learning, {why}" if why else ""))
        return {"learn": why is None, "stopped": why, "learning_usd": spent}

    async def _learn(self) -> None:
        batch = self._batch()
        runs = [await self._train(i, task_id) for i, task_id in enumerate(batch)]
        self.exposures += len(batch)
        if self.cfg.learning.consolidation:
            await self._consolidate()
        await self._snapshot_memory()
        if self.cfg.learning.evolution:
            await self._evolve([r["trajectory_id"] for r in runs])

    def _batch(self) -> list[str]:
        train, size = self.m.split.train, self.cfg.schedule.train_batch
        room = max(0, self.cfg.budget.train_exposures - self.exposures)
        start = (self.g - 1) * size
        return [train[(start + i) % len(train)] for i in range(min(size, len(train), room))]

    async def _snapshot_memory(self) -> None:
        types = [MemoryType.EPISODIC]
        if self.cfg.learning.consolidation:
            types += [MemoryType.SEMANTIC, MemoryType.PROCEDURAL]

        async def snapshot() -> Step:
            return {"snapshot_id": (await self.s.memory.snapshot(types, scope=self.id)).snapshot_id}

        self.agent.memory_snapshot_id = (await self._step("memory", snapshot))["snapshot_id"]

    # ------------------------------------------------------------------ agent runs

    async def _run_agent(
        self,
        task_id: str,
        purpose: RunPurpose,
        harness: HarnessBundle,
        library: SkillLibrary | None,
        run_id: str,
    ) -> tuple[Trajectory, TaskEvaluation]:
        """One graded run, repeated after an environment fault."""
        for _ in range(FAULT_RERUNS + 1):
            trajectory, evaluation = await self._run_once(task_id, purpose, harness, library, run_id)
            if evaluation.attribution is not Attribution.ENVIRONMENT:
                break
            self.breaker.check()  # an outage must stop the experiment, not become this run's missing result
        mark = (
            "ungraded"
            if evaluation.attribution is Attribution.ENVIRONMENT
            else ("pass" if evaluation.passed else "fail")
        )
        self._progress(f"   {purpose.value:<11} {task_id:<32} {trajectory.outcome} {mark} ${trajectory.cost_usd:.4f}")
        return trajectory, evaluation

    async def _run_once(
        self, task_id: str, purpose: RunPurpose, harness: HarnessBundle, library: SkillLibrary | None, run_id: str
    ) -> tuple[Trajectory, TaskEvaluation]:
        s, task, limits = self.s, self.m.tasks[task_id], self.cfg.limits
        sealed = purpose is RunPurpose.TEST_EVAL
        store = self.m.sealed if sealed else self.trajectories
        self.breaker.check()
        s.ledger.ensure_room(limits.max_usd + RUN_OVERSHOOT_USD)
        view = self._view(conceal=sealed)
        header = TrajectoryHeader(
            task_id=task_id,
            agent_version_hash=harness.content_hash(),
            model_config_hashes={Workload.CODER: s.coder_config.content_hash()},
            purpose=purpose,
            seed=self.cfg.seed,
            repository=task.repository,
            limits=limits,
            memory_snapshot_id=view.snapshot_id,
            experiment_id=self.id,
        )
        artifacts = TrackingArtifactStore(s.blobs)
        loop = AgentLoop(self.coder, s.coder_config, self.sandboxes, s.repos, artifacts, s.redactor)
        sink = store.sink(header, artifacts)
        result, info = await loop.run_detailed(task, harness, view, limits, sink, self.cfg.seed, library)
        trajectory = assemble_trajectory(
            header,
            list(sink.events),
            result,
            started_at=sink.started_at,
            ended_at=info.ended_at or s.clock(),
            sandbox_image_id=info.sandbox_image_id,
            sandbox_ms=info.sandbox_ms,
        )
        await store.finalize(trajectory, artifacts.records.values())
        report: GradeReport | None = None
        if trajectory.outcome is not RunOutcome.ENV_ERROR:
            patch = artifacts.get(result.final_patch_ref).decode("utf-8") if result.final_patch_ref else ""
            try:
                report = await s.grader.grade(task, patch)
            except SandboxError as exc:
                self._progress(f"   grading {task_id} hit an environment fault: {exc}")
        evidence = None
        if report is not None and sealed:
            graded = TrackingArtifactStore(s.blobs)
            evidence = graded.put(evidence_bytes(report), "application/json")
            await self.m.sealed.register_artifacts(graded.records.values())
        return trajectory, task_evaluation(new_id(), run_id, trajectory, report, evidence)

    async def _record(
        self, task_id: str, purpose: RunPurpose, harness: HarnessBundle, library: SkillLibrary | None
    ) -> tuple[Step, Trajectory]:
        """A core run (train or trial) as the learner may know it: the outcome and whether it passed, nothing else."""
        trajectory, e = await self._run_agent(task_id, purpose, harness, library, self.id)
        record = {
            "task_id": task_id,
            "trajectory_id": trajectory.trajectory_id,
            "outcome": str(trajectory.outcome),
            "passed": None if e.attribution is Attribution.ENVIRONMENT else e.passed,
            "cost_usd": trajectory.cost_usd,
        }
        return record, trajectory

    async def _train(self, i: int, task_id: str) -> Step:
        async def run() -> Step:
            return (await self._record(task_id, RunPurpose.TRAIN, self.agent.harness, self.agent.library))[0]

        record = await self._step(f"train/{i}", run, "train")

        async def learn() -> Step:
            trajectory = await self.trajectories.get(record["trajectory_id"])
            report = await Analyzer(artifacts=self.s.blobs).report(
                trajectory, record["passed"], self.m.tasks[task_id].tags
            )
            known = await self.experiences.find(trajectory_id=trajectory.trajectory_id)
            if known:  # interrupted after the experiences were stored
                experiences = tuple(e.experience for e in known)
            else:
                await self.experiences.record(report)
                experiences = report.experiences
            await self.consolidator.episodic(trajectory, experiences, record["passed"])
            return {"experiences": len(experiences)}

        await self._step(f"learn/{i}", learn, "analyze")
        return record

    # ------------------------------------------------------------------ consolidation and skills (B2 and later)

    async def _patterns(self) -> list[Pattern]:
        st = self.settings
        return await self.experiences.patterns(st.min_members, st.min_tasks, scope=self.id)

    async def _consolidate(self) -> None:
        async def cluster() -> Step:
            st = self.settings
            await self.experiences.cluster(self.s.memory.embedder, st.cluster_threshold, scope=self.id)
            patterns = await self._patterns()
            await self.consolidator.semantic(patterns)
            fresh = sorted(p.cluster_id for p in patterns if p.cluster_id not in self.attempted)
            return {"patterns": len(patterns), "attempt": fresh[: st.skills_per_generation]}

        validated = False
        for cluster_id in (await self._step("cluster", cluster))["attempt"]:
            self.attempted.add(cluster_id)
            validated = await self._skill(cluster_id) or validated
        if validated:
            await self._adopt_skills()

    async def _skill(self, cluster_id: str) -> bool:
        s = self.s

        async def propose() -> Step:
            pattern = next(p for p in await self._patterns() if p.cluster_id == cluster_id)
            examples = [await self.trajectories.get(t) for t in pattern.trajectory_ids[:MAX_EXAMPLES]]
            self.breaker.check()
            outcome = await SkillExtractor(self.breaker.provider(s.extractor), s.extractor_config).propose(
                pattern, examples
            )
            if outcome.skill is None:
                return {"skill_id": None, "rejected": outcome.rejected}
            skill = await self.skills.propose(
                outcome.skill, f"skill-extractor:{outcome.model_config_hash}", scope=self.id
            )
            await self.skills.start_trial(skill.skill_id)
            # never tried on a task it was built from; as many pairs as the exposure budget still allows
            tasks = [t for t in self.m.split.trial if t not in set(pattern.task_ids)]
            room = max(0, self.cfg.budget.train_exposures - self.exposures) // 2
            return {"skill_id": skill.skill_id, "tasks": tasks[: min(self.settings.trial_rule.min_pairs, room)]}

        proposed = await self._step(f"skill/{cluster_id}/propose", propose, "extract")
        skill_id = proposed["skill_id"]
        if skill_id is None:
            self._progress(f"   no skill for {cluster_id}: {proposed['rejected']}")
            return False
        skill = await self.skills.get(skill_id)
        current = () if self.agent.library is None else self.agent.library.skills
        library = SkillLibrary(snapshot_id=f"trial:{skill_id}", skills=(*current, skill), trial_of=skill_id)
        with_harness = with_skills(self.agent.harness, f"trial:{skill_id}")
        pairs = []
        for task_id in proposed["tasks"]:

            async def pair(task_id: str = task_id) -> Step:
                await self.registry.register(
                    with_harness, self.agent.harness.content_hash(), origin="overlay", relation="overlay"
                )
                purpose = RunPurpose.SKILL_TRIAL
                with_run, trajectory = await self._record(task_id, purpose, with_harness, library)
                without_run, _ = await self._record(task_id, purpose, self.agent.harness, self.agent.library)
                invoked = any(isinstance(e, SkillInvoked) and e.skill_id == skill_id for e in trajectory.events)
                return {"with": with_run, "without": without_run, "invoked": invoked}

            pairs.append((task_id, await self._step(f"skill/{cluster_id}/pair/{task_id}", pair, "trial")))
        self.exposures += 2 * len(pairs)

        async def decide() -> Step:
            recorded = await self.skills.trials(skill_id)
            if recorded:  # interrupted after the trial was stored
                trial = recorded[0]
            else:
                kept = tuple(
                    TrialPair(
                        task_id=t,
                        with_trajectory_id=p["with"]["trajectory_id"],
                        without_trajectory_id=p["without"]["trajectory_id"],
                        with_passed=p["with"]["passed"],
                        without_passed=p["without"]["passed"],
                        invoked=p["invoked"],
                    )
                    for t, p in pairs
                    if p["with"]["passed"] is not None and p["without"]["passed"] is not None
                )
                decision, diff, reason = decide_trial(self.settings.trial_rule, kept)
                trial = SkillTrial(
                    trial_id=new_id(),
                    skill_id=skill_id,
                    skill_version=skill.version,
                    rule=self.settings.trial_rule,
                    pairs=kept,
                    paired_diff=diff,
                    regressions=sum(p.without_passed and not p.with_passed for p in kept),
                    invocations=sum(p.invoked for p in kept),
                    decision=decision,
                    reason=reason,
                )
                await self.skills.record_trial(trial)
            if trial.decision is SkillValidationStatus.VALIDATED:
                await self.consolidator.procedural(await self.skills.get(skill_id), trial)
            return {"decision": trial.decision.value, "trial_id": trial.trial_id, "reason": trial.reason}

        decided = await self._step(f"skill/{cluster_id}/decide", decide, "trial")
        self._progress(f"   skill {skill.name}: {decided['decision']} ({decided['reason']})")
        return bool(decided["decision"] == SkillValidationStatus.VALIDATED.value)

    async def _adopt_skills(self) -> None:
        """The trial is the evidence: the current agent gets the new skill snapshot and changes in nothing else."""

        async def snapshot() -> Step:
            return {"snapshot_id": (await self.skills.snapshot(scope=self.id)).snapshot_id}

        library = await self.skills.library((await self._step("skills/snapshot", snapshot, "trial"))["snapshot_id"])
        old = self.agent.harness
        new = with_skills(old, library.snapshot_id)

        async def adopt() -> Step:
            old_hash, new_hash = old.content_hash(), new.content_hash()
            await self.registry.register(new, old_hash, origin="overlay", relation="overlay", generation=self.g)
            if self.cfg.learning.evolution and await self.gate.active(self.id, self.agent_id) != new_hash:
                reason = f"skill snapshot {library.snapshot_id}: {len(library.skills)} validated skill(s)"
                await self.gate.adopt_skills(self.id, self.agent_id, old_hash, new_hash, reason)
            return {"agent_version": new_hash}

        await self._step("skills/adopt", adopt, "trial")
        self.agent.harness, self.agent.library = new, library

    # ------------------------------------------------------------------ evolution (B3, B4, ablations)

    async def _start_evolution(self) -> None:
        selector = self.cfg.learning.selector
        assert selector is not None  # noqa: S101 - LearningConfig guarantees it

        async def start() -> Step:
            agent_id = await self.registry.ensure_agent(AGENT_NAME, "The agent under improvement")
            if await self.gate.active(self.id, agent_id) is None:
                await self.gate.initialize(self.id, agent_id, self.agent.harness.content_hash(), "initial agent")
            if not await self.policies.history(self.id):
                await self.policies.initialize(self.id, selector, seed=self.cfg.seed)
            return {"agent_id": agent_id}

        self.agent_id = (await self._step("evolution", start))["agent_id"]

    async def _evolve(self, trajectory_ids: Sequence[str]) -> None:
        reward_config = self.cfg.learning.reward
        assert reward_config is not None  # noqa: S101 - LearningConfig guarantees it

        async def choose() -> Step:
            patterns = await self._patterns()
            if not patterns:
                return {"choice_id": None, "why": "no recurring failure pattern"}
            policy = await self.policies.load(self.id)
            cycle = await self.history.cycle(trajectory_ids, self.g, scope=self.id)
            arms = await self.history.arms(self.id)
            context = build_context(policy.state.features, cycle, arms, policy.record.selector.arms)
            choice = await self.policies.choose(self.id, context, self.g)
            category = cycle.dominant_category
            return {
                "choice_id": choice.choice_id,
                "arm": choice.arm.value,
                "category": None if category is None else category.value,
            }

        chosen = await self._step("choice", choose)
        if chosen["choice_id"] is None:
            self._progress(f"   no strategy choice: {chosen['why']}")
            return
        choice = await self.policies.choice(chosen["choice_id"])
        parent = self.agent.harness

        async def propose() -> Step:
            patterns = await self._patterns()
            category = None if chosen["category"] is None else FailureCategory(chosen["category"])
            evidence = evidence_from(patterns, category)
            assert evidence is not None  # noqa: S101 - a choice is made only with a pattern
            self.breaker.check()
            generator = CandidateGenerator(self.breaker.provider(self.s.improver), self.s.improver_config)
            outcome = await generator.propose(parent, choice.arm, evidence, n=self.cfg.schedule.candidates_per_choice)
            # charged from the ledger, so calls of an interrupted attempt count too
            spent = sum(self.s.ledger.spent_on(self._tag("improve")).values())
            dump: Step = _OUTCOME.dump_python(outcome, mode="json")
            return dump | {"cost_usd": spent}

        outcome = _OUTCOME.validate_python(await self._step("propose", propose, "improve"))
        self._progress(f"   strategy {choice.arm.value}: {len(outcome.proposals)} proposal(s)")
        ids = []
        for i, proposal in enumerate(outcome.proposals):

            async def record(i: int = i, proposal: Any = proposal) -> Step:
                candidate_id = await self._free_candidate_id(i)
                try:
                    await self.archive.get(candidate_id)
                except ArchiveError:
                    archive = CandidateArchive(self.s.learner, self.s.harness_store, id_factory=lambda: candidate_id)
                    await archive.record(
                        parent,
                        proposal,
                        created_by=f"improver:{proposal.model_config_hash}",
                        scope=self.id,
                        choice_id=choice.choice_id,
                        generation=self.g,
                        generation_cost_usd=outcome.cost_per_proposal_usd,
                    )
                return {"candidate_id": candidate_id}

            ids.append((await self._step(f"candidate/{i}", record))["candidate_id"])
        waiting = [c for c in ids if (await self.archive.get(c)).status is CandidateStatus.AWAITING_APPROVAL]
        if waiting:
            raise ApprovalRequiredError(self.id, waiting)
        for i, candidate_id in enumerate(ids):
            await self._step(f"evaluate/{i}", lambda c=candidate_id: self._evaluate(c), "select")  # type: ignore[misc]

        async def reward() -> Step:
            issued = await RewardIssuer(self.s.evaluator, reward_config).issue(choice.choice_id)
            if issued is None:
                return {"reward_id": None, "reward": None}
            if issued.reward_id not in {r.reward_id for r in await self.policies.history(self.id)}:
                await self.policies.learn(issued)
            return {"reward_id": issued.reward_id, "reward": issued.reward}

        rewarded = await self._step("reward", reward)

        async def active() -> Step:
            return {"agent_version": await self.gate.active(self.id, self.agent_id)}

        self.agent.harness = await self.registry.get((await self._step("active", active))["agent_version"])
        self._progress(f"   reward {rewarded['reward']}")

    async def _free_candidate_id(self, i: int) -> str:
        """The candidate's own id; a new one only if an interruption left its branch without a database row (a
        branch is never moved, so that commit stays as an unreferenced leftover)."""
        attempt = 0
        while True:
            candidate_id = self._uuid("candidate", i, attempt)
            if self.s.harness_store.branch(candidate_id) is None:
                return candidate_id
            try:
                await self.archive.get(candidate_id)
            except ArchiveError:
                attempt += 1
            else:
                return candidate_id

    async def _evaluate(self, candidate_id: str) -> Step:
        s, cfg = self.s, self.cfg
        candidate = await self.archive.get(candidate_id)
        if candidate.status in (CandidateStatus.PROMOTED, CandidateStatus.REJECTED):
            # decided by the gate before an interruption, or denied by a human
            return {"candidate_id": candidate_id, "decision": candidate.status.value}
        if candidate.status is CandidateStatus.INVALID:
            return {"candidate_id": candidate_id, "decision": "invalid"}
        if candidate.parent_version_hash != await self.gate.active(self.id, self.agent_id):
            return {"candidate_id": candidate_id, "decision": "superseded"}  # a sibling was promoted
        services = EvaluationServices(
            coder=self.coder,
            coder_config=s.coder_config,
            sandboxes=self.sandboxes,
            repos=s.repos,
            blobs=s.blobs,
            redactor=s.redactor,
            engine=s.evaluator,
            grader=s.grader,
            ledger=s.ledger,
            clock=s.clock,
        )
        evaluator = PairedEvaluator(
            services,
            self.m.tasks,
            self.m.split.selection,
            cfg.promotion,
            experiment_id=self.id,
            agent_id=self.agent_id,
            limits=cfg.limits,
            seed=cfg.seed,
            view=self._view(conceal=True),
            library=self.agent.library,
            progress=self._progress,
        )
        outcome = await evaluator.evaluate(candidate_id)
        return {"candidate_id": candidate_id, "decision": outcome.decision.value}

    # ------------------------------------------------------------------ measurement

    async def _checkpoint(self) -> None:
        if self.g not in self.cfg.schedule.test_checkpoints:
            return
        earlier = await self.log.results()
        if any(r.generation == self.g for r in earlier):
            return
        version, memory, skills = self.agent.state
        result_id = self._uuid("checkpoint")
        same = next(
            (
                r
                for r in earlier
                if r.reused_from is None
                and (r.agent_version_hash, r.memory_snapshot_id, r.skill_snapshot_id) == (version, memory, skills)
            ),
            None,
        )
        if same is not None:
            evaluations = list(same.evaluations)
        else:
            evaluations = []
            for task_id in self.m.split.test:

                async def run(task_id: str = task_id) -> Step:
                    _, e = await self._run_agent(
                        task_id, RunPurpose.TEST_EVAL, self.agent.harness, self.agent.library, result_id
                    )
                    return e.model_dump(mode="json")

                step = await self._step(f"test/{task_id}", run, TEST_PHASE)
                evaluations.append(TaskEvaluation.model_validate(step))
        await self.log.record(
            CheckpointResult(
                result_id=result_id,
                experiment_id=self.id,
                generation=self.g,
                agent_version_hash=version,
                memory_snapshot_id=memory,
                skill_snapshot_id=skills,
                learning_usd=self.learning_usd(),
                test_usd=sum(self.s.ledger.spent_on(self._tag(TEST_PHASE)).values()),
                reused_from=None if same is None else same.generation,
                evaluations=tuple(evaluations),
            )
        )
        graded = [e for e in evaluations if e.attribution is not Attribution.ENVIRONMENT]
        self._progress(
            f"   checkpoint {self.g}: {sum(e.passed for e in graded)}/{len(graded)} passed"
            + ("" if same is None else f" (agent unchanged since generation {same.generation})")
        )

    async def _complete(self) -> Step:
        """Close the books: every stored run's cost must be in the ledger. The ledger may hold more (interrupted
        runs were paid for too); it may never hold less."""
        by_phase: dict[str, float] = {}
        for tag, usd in self.s.ledger.spent_on(f"{self.id}/").items():
            phase = tag.rsplit("/", 1)[1]
            by_phase[phase] = by_phase.get(phase, 0.0) + usd
        stored = await self.trajectories.cost_of(self.id) + await self.m.sealed.cost_of(self.id)
        paid = sum(by_phase.get(p, 0.0) for p in ("train", "trial", "select", TEST_PHASE))
        if paid < stored - COST_SLACK:
            raise ExperimentError(f"{self.id}: stored runs cost ${stored:.6f} but the ledger has only ${paid:.6f}")
        return {
            "learning_usd": self.learning_usd(),
            "usd_by_phase": by_phase,
            "stored_runs_usd": stored,
            "interrupted_runs_usd": max(0.0, paid - stored),
            "exposures": self.exposures,
            "agent_version": self.agent.harness.content_hash(),
        }
