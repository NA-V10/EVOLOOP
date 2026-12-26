"""Trajectory header plus events, and the runtime's run result."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import model_validator

from evoloop.contracts.base import Contract
from evoloop.contracts.enums import RunOutcome, RunPurpose, Workload
from evoloop.contracts.events import TrajectoryEvent
from evoloop.contracts.ids import (
    ArtifactRef,
    ContentHash,
    Identifier,
    NonNegFloat,
    NonNegInt,
    Timestamp,
)
from evoloop.contracts.model import Usage
from evoloop.contracts.task import ExecutionLimits, RepositoryRef
from evoloop.contracts.tools import TestSummary


class RunResult(Contract):
    trajectory_id: Identifier
    outcome: RunOutcome
    final_patch_ref: ArtifactRef | None = None
    usage: Usage
    cost_usd: NonNegFloat
    wall_ms: NonNegFloat


class Trajectory(Contract):
    schema_version: Literal["trajectory/1"] = "trajectory/1"
    trajectory_id: Identifier
    task_id: Identifier
    agent_version_hash: ContentHash
    learning_policy_id: Identifier | None = None
    model_config_hashes: dict[Workload, ContentHash]
    memory_snapshot_id: Identifier | None = None
    experiment_id: Identifier | None = None
    purpose: RunPurpose
    seed: int
    repeat_idx: NonNegInt = 0
    repository: RepositoryRef
    limits: ExecutionLimits
    sandbox_image_id: ContentHash | None = None
    """Docker image ID the run executed in (part of the environment manifest)."""
    started_at: Timestamp
    ended_at: Timestamp | None = None
    outcome: RunOutcome | None = None
    visible_tests: TestSummary | None = None
    final_patch_ref: ArtifactRef | None = None
    recording_ref: ArtifactRef | None = None
    """Recorded model responses (JSONL, redacted) that let ``evoloop replay`` re-run this trajectory (ADR-016)."""
    usage: Usage = Usage()
    cost_usd: NonNegFloat = 0.0
    wall_ms: NonNegFloat = 0.0
    sandbox_ms: NonNegFloat = 0.0
    events: tuple[TrajectoryEvent, ...] = ()

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        if Workload.CODER not in self.model_config_hashes:
            raise ValueError("a trajectory must record the coder model config")
        seqs = [e.seq for e in self.events]
        if seqs != list(range(len(seqs))):
            raise ValueError("event seq numbers must be contiguous from 0")
        if any(e.trajectory_id != self.trajectory_id for e in self.events):
            raise ValueError("event trajectory_id mismatch")
        if (self.ended_at is None) != (self.outcome is None):
            raise ValueError("ended_at and outcome are set together when the trajectory is finalised")
        if self.ended_at is not None and self.ended_at < self.started_at:
            raise ValueError("ended_at precedes started_at")
        return self
