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
from evoloop.contracts.enums import MemoryType, ProvenanceSource, RunPurpose, Workload
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.ids import new_id
from evoloop.contracts.memory import RetrievalQuery
from evoloop.contracts.skill import Skill, SkillLibrary, SkillTrial, TrialPair, TrialRule, decide_trial
from evoloop.contracts.trajectory import Trajectory
from evoloop.memory.consolidation import Consolidator
from evoloop.memory.embedding import HashingEmbedder
from evoloop.memory.skills import SkillStore
from evoloop.memory.store import MemoryStore
from evoloop.memory.vector import QdrantIndex
from evoloop.registry.store import PostgresRegistry
from evoloop.trajectory.artifacts import InMemoryArtifactStore
from evoloop.trajectory.store import TrackingArtifactStore, TrajectoryStore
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


def proposed_skill(evidence: Sequence[tuple[ProvenanceSource, str]], name: str = "inspect_failure") -> Skill:
    """A proposed skill with real UUIDs, citing ``evidence``."""
    sid = new_id()
    data = factories.skill().model_dump(mode="json") | {
        "skill_id": sid,
        "lineage_id": sid,
        "name": name,
        "evidence": [{"source_type": t.value, "source_id": i, "relation": "derived_from"} for t, i in evidence],
    }
    return Skill.model_validate(data)


async def trial_runs(
    engine: AsyncEngine, task_ids: Sequence[str], artifacts: TrackingArtifactStore | None = None
) -> list[tuple[str, Trajectory, Trajectory]]:
    """(task, with-skill run, without-skill run) pairs stored as finalized skill_trial trajectories."""
    artifacts = artifacts or tracking_store()
    out = []
    for task in task_ids:
        a = sample_trajectory(artifacts, purpose=RunPurpose.SKILL_TRIAL, task_id=task)
        b = sample_trajectory(artifacts, purpose=RunPurpose.SKILL_TRIAL, task_id=task)
        for t in (a, b):
            await TrajectoryStore(engine).save(t, artifacts.records.values())
        out.append((task, a, b))
    return out


async def populate_skills(engine: AsyncEngine, evidence_trajectory: str) -> SkillLibrary:
    """One skill through its whole lifecycle (proposed, in trial, validated by a recorded trial), in a snapshot."""
    store = SkillStore(engine)
    skill = await store.propose(proposed_skill([(ProvenanceSource.TRAJECTORY, evidence_trajectory)]), "test")
    await store.start_trial(skill.skill_id)
    pairs = tuple(
        TrialPair(
            task_id=task,
            with_trajectory_id=a.trajectory_id,
            without_trajectory_id=b.trajectory_id,
            with_passed=True,
            without_passed=i == 1,
            invoked=True,
        )
        for i, (task, a, b) in enumerate(await trial_runs(engine, ["repo00-t01", "repo00-t02"]))
    )
    decision, diff, reason = decide_trial(TrialRule(), pairs)
    await store.record_trial(
        SkillTrial(
            trial_id=new_id(),
            skill_id=skill.skill_id,
            skill_version=skill.version,
            rule=TrialRule(),
            pairs=pairs,
            paired_diff=diff,
            regressions=0,
            invocations=2,
            decision=decision,
            reason=reason,
        )
    )
    return await store.snapshot()
