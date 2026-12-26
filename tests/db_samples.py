"""Database-ready sample trajectories: real UUIDv7 ids, registered harness and model config, stored artifacts.

Built from ``tests.factories.trajectory()``, which contains one event of every type.
"""

from __future__ import annotations

import json

from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.contracts.enums import RunPurpose, Workload
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.ids import new_id
from evoloop.contracts.trajectory import Trajectory
from evoloop.registry.store import PostgresRegistry
from evoloop.trajectory.artifacts import InMemoryArtifactStore
from evoloop.trajectory.store import TrackingArtifactStore
from tests import factories


def tracking_store() -> TrackingArtifactStore:
    return TrackingArtifactStore(InMemoryArtifactStore())


async def register_basics(engine: AsyncEngine) -> None:
    registry = PostgresRegistry(engine)
    await registry.register(factories.v0_bundle(), origin="seed")
    await registry.register_model_config(factories.coder_model())


def sample_trajectory(
    artifacts: TrackingArtifactStore,
    *,
    purpose: RunPurpose = RunPurpose.TRAIN,
    task_id: str = "repo00-t00",
    experiment_id: str | None = None,
) -> Trajectory:
    tid = new_id()
    blob = artifacts.put(f"diff --git a/src/ranges.py b/src/ranges.py\n# {tid}\n".encode(), "text/x-diff")
    text = factories.trajectory().model_dump_json()
    version = factories.v0_bundle().content_hash()
    text = text.replace("traj-1", tid).replace(factories.H2, blob).replace(factories.H, version)
    data = json.loads(text.replace("repo00-t00", task_id))
    data["model_config_hashes"] = {str(Workload.CODER): factories.coder_model().content_hash()}
    data["purpose"] = str(purpose)
    data["experiment_id"] = experiment_id
    return Trajectory.model_validate(data)


def child_bundle(note: str = "child") -> HarnessBundle:
    """A distinct version derived from v0 (one extra lesson)."""
    data = factories.v0_bundle().model_dump(mode="json")
    data["instructions"]["lessons"] = [*data["instructions"]["lessons"], f"Lesson for the {note} version."]
    return HarnessBundle.model_validate(data)
