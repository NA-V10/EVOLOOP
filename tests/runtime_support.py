"""Shared builders for runtime tests (unit and docker-backed)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from evoloop.contracts.enums import RunPurpose, Workload
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.model import ModelConfig
from evoloop.contracts.task import ExecutionLimits, TaskSpec
from evoloop.runtime.loop import AgentLoop, LoopSettings
from evoloop.runtime.providers.fake import FakeProvider, FakeRule, FakeScript
from evoloop.runtime.redaction import Redactor
from evoloop.runtime.repos import LocalRepoResolver
from evoloop.trajectory.artifacts import InMemoryArtifactStore
from evoloop.trajectory.sinks import TrajectoryHeader
from tests.factories import ROOT, coder_model, v0_bundle

TOY = ROOT / "benchmarks" / "toy"


def toy_tasks() -> dict[str, TaskSpec]:
    data = yaml.safe_load((TOY / "tasks.yaml").read_text(encoding="utf-8"))
    return {t["task_id"]: TaskSpec.model_validate(t) for t in data["tasks"]}


def toy_resolver() -> LocalRepoResolver:
    return LocalRepoResolver({p.name: p for p in (TOY / "repos").iterdir() if p.is_dir()})


def limits(**overrides: Any) -> ExecutionLimits:
    base: dict[str, Any] = {
        "max_steps": 30,
        "max_tokens": 1_000_000,
        "wall_seconds": 300,
        "max_usd": 1.0,
        "command_timeout_seconds": 60,
    }
    base.update(overrides)
    return ExecutionLimits(**base)


def harness(**workflow: Any) -> HarnessBundle:
    b = v0_bundle()
    if not workflow:
        return b
    data = b.model_dump(mode="json")
    data["workflow"].update(workflow)
    return HarnessBundle.model_validate(data)


def make_loop(
    rules: list[FakeRule],
    factory: Any,
    *,
    secrets: tuple[str, ...] = (),
    config: ModelConfig | None = None,
    settings: LoopSettings | None = None,
) -> tuple[AgentLoop, FakeProvider, InMemoryArtifactStore]:
    cfg = config or coder_model()
    provider = FakeProvider(FakeScript(rules=tuple(rules)), cfg)
    store = InMemoryArtifactStore()
    loop = AgentLoop(provider, cfg, factory, toy_resolver(), store, Redactor(secrets), settings=settings)
    return loop, provider, store


def header(task: TaskSpec, h: HarnessBundle, lim: ExecutionLimits, seed: int = 1) -> TrajectoryHeader:
    return TrajectoryHeader(
        task_id=task.task_id,
        agent_version_hash=h.content_hash(),
        model_config_hashes={Workload.CODER: coder_model().content_hash()},
        purpose=RunPurpose.TRAIN,
        seed=seed,
        repository=task.repository,
        limits=lim,
    )


__all__ = ["TOY", "Path", "harness", "header", "limits", "make_loop", "toy_resolver", "toy_tasks"]
