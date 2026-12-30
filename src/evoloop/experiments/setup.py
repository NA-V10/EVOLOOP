"""What an experiment runs on: the task split, the learning settings, the services, and the checks that come before
anything is run or spent (ADR-023, ADR-027). :mod:`evoloop.experiments.manager` does the running.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import yaml
from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.analysis.store import CLUSTER_THRESHOLD
from evoloop.contracts.base import canonical_json, sha256_hex
from evoloop.contracts.benchmark import BenchmarkManifest
from evoloop.contracts.experiment import ExperimentConfig
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.model import ModelConfig
from evoloop.contracts.protocols import ArtifactStore, ModelProvider
from evoloop.contracts.skill import TrialRule
from evoloop.evaluation.engine import TaskGrader
from evoloop.evolution.harness_store import HarnessStore
from evoloop.experiments.fairness import check_fairness
from evoloop.experiments.overlay import OverlaySettings
from evoloop.memory.store import MemoryStore
from evoloop.runtime.redaction import Redactor
from evoloop.runtime.repos import LocalRepoResolver
from evoloop.runtime.sandbox.base import SandboxFactory
from evoloop.runtime.spend import SpendLedger

RUN_OVERSHOOT_USD = 0.01
"""Slack over ``limits.max_usd``: the per-run guard stops a run after the call that crosses its limit."""


class ExperimentError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------- split and settings


@dataclass(frozen=True)
class PilotSplit:
    """A repository-disjoint train/selection/test split, with some train-repository tasks reserved for skill trials.
    The selection split is optional: only experiments that promote candidates (B3, B4, ablations) need one.

    Trial tasks are never train tasks, so a skill is always tried on tasks outside the evidence it was built from.
    """

    name: str
    manifest_hash: str
    train_repositories: tuple[str, ...]
    test_repositories: tuple[str, ...]
    train: tuple[str, ...]
    test: tuple[str, ...]
    trial: tuple[str, ...] = ()
    selection_repositories: tuple[str, ...] = ()
    selection: tuple[str, ...] = ()

    @classmethod
    def load(cls, path: Path, manifest: BenchmarkManifest) -> PilotSplit:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if raw.get("manifest_hash") != manifest.content_hash():
            raise ExperimentError(f"split {path} is for manifest {raw.get('manifest_hash')}, not this benchmark")
        train_repos = tuple(sorted(raw["train_repositories"]))
        test_repos = tuple(sorted(raw["test_repositories"]))
        selection_repos = tuple(sorted(raw.get("selection_repositories") or ()))
        named = [*train_repos, *selection_repos, *test_repos]
        if len(set(named)) != len(named):
            raise ExperimentError("train, selection and test repositories overlap")
        known = {t.repository.name for t in manifest.tasks}
        unknown = set(named) - known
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
            selection_repositories=selection_repos,
            selection=tuple(t.task_id for t in tasks if t.repository.name in selection_repos),
        )

    def digest(self) -> str:
        parts = [self.name, self.manifest_hash, self.train_repositories, self.test_repositories, self.trial]
        if self.selection_repositories:
            parts.append(self.selection_repositories)
        return "sha256:" + sha256_hex(canonical_json(parts))


@dataclass(frozen=True)
class LearningSettings:
    """Pre-registered learning parameters, the same for every configuration of a study (hashed into its plan)."""

    overlay: OverlaySettings = field(default_factory=OverlaySettings)
    cluster_threshold: float = CLUSTER_THRESHOLD
    min_members: int = 2
    min_tasks: int = 2
    """A pattern needs this many experiences, over this many tasks, to be consolidated or aimed at."""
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


@dataclass
class Services:
    coder: ModelProvider
    coder_config: ModelConfig
    extractor: ModelProvider
    extractor_config: ModelConfig
    sandboxes: SandboxFactory
    repos: LocalRepoResolver
    improver: ModelProvider
    improver_config: ModelConfig
    learner: AsyncEngine
    """Connected as the learner role: core trajectories, experiences, memory, skills, candidates, policies."""
    evaluator: AsyncEngine
    """Connected as the evaluation role: sealed runs and results, comparisons, rewards, pointers, the journal."""
    memory: MemoryStore
    grader: TaskGrader
    harness_store: HarnessStore
    blobs: ArtifactStore
    redactor: Redactor
    ledger: SpendLedger
    """Every model call must go through it (wrap providers in ``MeteredProvider``): learning cost is read from it."""
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)


def check_configs(
    configs: Sequence[ExperimentConfig],
    v0: HarnessBundle,
    split: PilotSplit,
    model_configs: Iterable[ModelConfig],
    bound: Sequence[ModelConfig],
) -> None:
    """Every check that can fail before anything runs or is spent. ``bound`` are the model configs the providers use."""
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
    for config in bound:
        if cfg.models[config.workload] != config.content_hash():
            raise ExperimentError(f"the {config.workload.value} model config is not the one the configs bind")
    if any(c.learning.evolution for c in configs) and not split.selection:
        raise ExperimentError("evolution (B3, B4, ablations) needs a selection split")
    if not split.test:
        raise ExperimentError("the split has no test tasks")
