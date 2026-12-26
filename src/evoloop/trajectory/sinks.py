"""Event sinks. M1: in-memory collection and trajectory assembly. Postgres persistence arrives in M2."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from evoloop.contracts.enums import RunOutcome, RunPurpose, Workload
from evoloop.contracts.events import TaskCompleted, TrajectoryEvent
from evoloop.contracts.model import Usage
from evoloop.contracts.task import ExecutionLimits, RepositoryRef
from evoloop.contracts.tools import TestSummary
from evoloop.contracts.trajectory import RunResult, Trajectory


class SinkError(RuntimeError):
    pass


class CollectingSink:
    """Collects events in order; enforces contiguous seq numbers and refuses events after finalisation."""

    def __init__(self) -> None:
        self.events: list[TrajectoryEvent] = []
        self.outcome: RunOutcome | None = None

    async def emit(self, event: TrajectoryEvent) -> None:
        if self.outcome is not None:
            raise SinkError("trajectory already finalised")
        if event.seq != len(self.events):
            raise SinkError(f"expected seq {len(self.events)}, got {event.seq}")
        if self.events and event.trajectory_id != self.events[0].trajectory_id:
            raise SinkError("event belongs to a different trajectory")
        self.events.append(event)

    async def finalize(self, outcome: RunOutcome) -> str:
        if not self.events:
            raise SinkError("cannot finalise an empty trajectory")
        self.outcome = outcome
        return self.events[0].trajectory_id


@dataclass(frozen=True)
class TrajectoryHeader:
    task_id: str
    agent_version_hash: str
    model_config_hashes: dict[Workload, str]
    purpose: RunPurpose
    seed: int
    repository: RepositoryRef
    limits: ExecutionLimits
    learning_policy_id: str | None = None
    memory_snapshot_id: str | None = None
    experiment_id: str | None = None
    repeat_idx: int = 0


def assemble_trajectory(
    header: TrajectoryHeader,
    events: list[TrajectoryEvent],
    result: RunResult,
    *,
    started_at: datetime,
    ended_at: datetime,
    sandbox_image_id: str | None,
    sandbox_ms: float,
) -> Trajectory:
    if not events or not isinstance(events[-1], TaskCompleted):
        raise SinkError("a finalised trajectory ends with task_completed")
    usage = Usage()
    visible: TestSummary | None = None
    for e in events:
        if e.type == "model_call":
            usage = usage + e.usage
        elif e.type == "test_result":
            visible = TestSummary(passed=e.passed, failed=e.failed, errors=e.errors)
    return Trajectory(
        trajectory_id=result.trajectory_id,
        task_id=header.task_id,
        agent_version_hash=header.agent_version_hash,
        learning_policy_id=header.learning_policy_id,
        model_config_hashes=header.model_config_hashes,
        memory_snapshot_id=header.memory_snapshot_id,
        experiment_id=header.experiment_id,
        purpose=header.purpose,
        seed=header.seed,
        repeat_idx=header.repeat_idx,
        repository=header.repository,
        limits=header.limits,
        sandbox_image_id=sandbox_image_id,
        started_at=started_at,
        ended_at=ended_at,
        outcome=result.outcome,
        visible_tests=visible,
        final_patch_ref=result.final_patch_ref,
        usage=usage,
        cost_usd=result.cost_usd,
        wall_ms=result.wall_ms,
        sandbox_ms=sandbox_ms,
        events=tuple(events),
    )
