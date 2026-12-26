"""Database-ready sample trajectories: real UUIDv7 ids, registered harness and model config, stored artifacts.

Built from ``tests.factories.trajectory()``, which contains one event of every type.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.analysis.analyzer import Analyzer
from evoloop.analysis.store import ExperienceStore
from evoloop.contracts.enums import MemoryType, RunPurpose, Workload
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.ids import new_id
from evoloop.contracts.memory import RetrievalQuery
from evoloop.contracts.trajectory import Trajectory
from evoloop.memory.consolidation import Consolidator
from evoloop.memory.embedding import HashingEmbedder
from evoloop.memory.store import MemoryStore
from evoloop.memory.vector import QdrantIndex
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


def memory_store(engine: AsyncEngine, client: AsyncQdrantClient | None = None, **kwargs: object) -> MemoryStore:
    """A memory store over ``engine`` with an in-process Qdrant index (no server needed)."""
    embedder = HashingEmbedder()
    local = client is None
    client = client or AsyncQdrantClient(location=":memory:")
    index = QdrantIndex(client, embedder.embedder_id, embedder.dim, payload_indexes=not local)
    return MemoryStore(engine, index, embedder, **kwargs)  # type: ignore[arg-type]


async def populate_memory(engine: AsyncEngine, trajectories: Sequence[Trajectory]) -> MemoryStore:
    """Analyze, record, cluster and consolidate stored train trajectories; snapshot and retrieve once."""
    store = memory_store(engine)
    experience_store = ExperienceStore(engine)
    consolidator = Consolidator(store)
    for t in trajectories:
        report = await Analyzer().report(t, False)
        await experience_store.record(report)
        await consolidator.episodic(t, report.experiences, False)
    await experience_store.cluster(store.embedder)
    await consolidator.semantic(await experience_store.patterns(min_members=1, min_tasks=1))
    snap = await store.snapshot()
    await store.retrieve(
        RetrievalQuery(text="visible tests fail", memory_types=tuple(MemoryType), snapshot_id=snap.snapshot_id)
    )
    return store
