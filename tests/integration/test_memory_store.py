"""M3 exit criteria against Postgres (+ in-process Qdrant): experiences, clustering, consolidation with provenance
back to trajectories, versioning, snapshots, logged retrieval, and the database guards behind them."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.analysis.analyzer import AnalysisReport, Analyzer
from evoloop.analysis.store import AlreadyAnalyzedError, ExperienceStore
from evoloop.contracts.enums import (
    Attribution,
    HypothesisStatus,
    MemoryStatus,
    MemoryType,
    ProvenanceSource,
    RunPurpose,
)
from evoloop.contracts.ids import new_id
from evoloop.contracts.memory import RetrievalQuery, SemanticKnowledgeItem
from evoloop.contracts.skill import ProvenanceRef
from evoloop.contracts.trajectory import Trajectory
from evoloop.db.engine import make_engine
from evoloop.db.settings import EVAL_ROLE, LEARNER_ROLE, DbSettings
from evoloop.memory.consolidation import ConsolidationRefusedError, Consolidator
from evoloop.memory.skills import SkillStore
from evoloop.memory.store import MemoryStore, MemoryStoreError, SnapshotMemoryView
from evoloop.trajectory.store import TrajectoryStore
from tests.db_samples import memory_store, proposed_skill, register_basics, sample_trajectory, tracking_store
from tests.integration.test_db_integrity import expect_error, sqlstate
from tests.pg_support import requires_postgres

pytestmark = requires_postgres
T0 = datetime(2026, 12, 1, tzinfo=UTC)


def run(settings: DbSettings, body: Callable[[AsyncEngine], Awaitable[None]]) -> None:
    async def main() -> None:
        engine = make_engine(settings)
        try:
            await register_basics(engine)
            await body(engine)
        finally:
            await engine.dispose()

    asyncio.run(main())


async def stored(engine: AsyncEngine, task_ids: list[str], purpose: RunPurpose = RunPurpose.TRAIN) -> list[Trajectory]:
    artifacts = tracking_store()
    out = [sample_trajectory(artifacts, task_id=t, purpose=purpose) for t in task_ids]
    for t in out:
        await TrajectoryStore(engine).save(t, artifacts.records.values())
    return out


def knowledge(statement: str, sources: list[tuple[ProvenanceSource, str]], **kw: object) -> SemanticKnowledgeItem:
    item_id = new_id()
    data: dict[str, object] = {
        "item_id": item_id,
        "lineage_id": item_id,
        "version": 1,
        "confidence": 0.6,
        "provenance": tuple(ProvenanceRef(source_type=s, source_id=i) for s, i in sources),
        "created_by": "test",
        "valid_from": T0,
        "statement": statement,
    } | kw
    return SemanticKnowledgeItem.model_validate(data)


def test_patterns_across_tasks_become_knowledge_traceable_to_trajectories(pg_db: DbSettings) -> None:
    async def body(engine: AsyncEngine) -> None:
        trajs = await stored(engine, ["repo00-t00", "repo00-t01", "repo01-t00"])
        experiences = ExperienceStore(engine)
        store = memory_store(engine)
        consolidator = Consolidator(store)
        for t in trajs:
            report = await Analyzer().report(t, False)
            assert await experiences.record(report) == len(report.diagnoses) == 2
            episode = await consolidator.episodic(t, report.experiences, False)
            trace = await store.trace(episode.item_id)
            assert trace.trajectory_ids == {t.trajectory_id}
            assert trace.experience_ids == {e.experience_id for e in report.experiences}
        with pytest.raises(AlreadyAnalyzedError):
            await experiences.record(await Analyzer().report(trajs[0], False))

        result = await experiences.cluster(store.embedder)
        assert result.assigned == 6 and len(result.new_clusters) == 2  # one per category, three members each
        assert (await experiences.cluster(store.embedder)).assigned == 0  # incremental: nothing left
        assert await experiences.patterns(min_members=4) == []
        assert await experiences.patterns(min_members=3, min_tasks=4) == []  # three tasks only
        patterns = await experiences.patterns(min_members=3, min_tasks=2)
        assert {str(p.category) for p in patterns} == {"test_interpretation", "tool_selection"}
        assert all(len(p.task_ids) == 3 and p.lesson for p in patterns)

        first = await consolidator.semantic(patterns)
        assert len(first.created) == 2 and not first.reinforced
        all_ids = {t.trajectory_id for t in trajs}
        for item_id in first.created:
            trace = await store.trace(item_id)
            assert trace.trajectory_ids == all_ids  # every consolidated item traces back to its trajectories
            assert len(trace.cluster_ids) == 1 and len(trace.experience_ids) == 3
            item = await store.get(item_id)
            assert item.confidence == pytest.approx(0.75)
        cluster_only = await store.add(  # provenance through the cluster alone still reaches every trajectory
            knowledge("Cluster-backed lesson.", [(ProvenanceSource.CLUSTER, patterns[0].cluster_id)])
        )
        assert (await store.trace(cluster_only.item_id)).trajectory_ids == all_ids
        again = await consolidator.semantic(patterns)
        assert not again.created and set(again.reinforced) == set(first.created)  # no duplicate knowledge

        stats = {(str(s.category), s.attribution): s.count for s in await experiences.failure_stats()}
        assert stats == {("test_interpretation", Attribution.MODEL): 3, ("tool_selection", Attribution.MODEL): 3}

    run(pg_db, body)


def test_environment_experiences_are_stored_but_never_clustered(pg_db: DbSettings) -> None:
    async def body(engine: AsyncEngine) -> None:
        (t,) = await stored(engine, ["repo00-t00"])
        report = await Analyzer().report(t, False)
        env = AnalysisReport(
            t.trajectory_id,
            Attribution.ENVIRONMENT,
            report.findings,
            tuple(
                type(d)(d.experience.model_copy(update={"attribution": Attribution.ENVIRONMENT}), d.signal)
                for d in report.diagnoses
            ),
        )
        experiences = ExperienceStore(engine)
        await experiences.record(env)
        assert (await experiences.cluster(memory_store(engine).embedder)).assigned == 0
        stored_env = await experiences.find(trajectory_id=t.trajectory_id)
        assert {s.experience.attribution for s in stored_env} == {Attribution.ENVIRONMENT}

    run(pg_db, body)


def test_pilot_and_unfinalized_runs_cannot_back_learning(pg_db: DbSettings) -> None:
    async def body(engine: AsyncEngine) -> None:
        (pilot,) = await stored(engine, ["repo00-t00"], RunPurpose.PILOT)
        report = AnalysisReport(
            pilot.trajectory_id,
            Attribution.MODEL,
            (),
            (await Analyzer().report(pilot.model_copy(update={"purpose": RunPurpose.TRAIN}), False)).diagnoses,
        )
        with pytest.raises(DBAPIError) as info:
            await ExperienceStore(engine).record(report)
        assert sqlstate(info.value) == "EV002" and "pilot" in str(info.value)
        store = memory_store(engine)
        with pytest.raises(DBAPIError) as info:
            await store.add(knowledge("pilot lesson", [(ProvenanceSource.TRAJECTORY, pilot.trajectory_id)]))
        assert sqlstate(info.value) == "EV002"
        with pytest.raises(ConsolidationRefusedError):
            await Consolidator(store).episodic(pilot, ())

    run(pg_db, body)


def test_versions_snapshots_and_logged_retrieval(pg_db: DbSettings) -> None:
    async def body(engine: AsyncEngine) -> None:
        (t,) = await stored(engine, ["repo00-t00"])
        src = [(ProvenanceSource.TRAJECTORY, t.trajectory_id)]
        store = memory_store(engine)
        v1 = await store.add(knowledge("Re-run the visible tests after the final edit before finishing.", src))
        other = await store.add(knowledge("Read a file before editing it.", src))
        assert v1.created and other.created
        snap = await store.snapshot()
        assert snap.item_count == 2

        old = await store.get(v1.item_id)
        new = old.model_copy(
            update={
                "item_id": new_id(),
                "version": 2,
                "supersedes": old.item_id,
                "valid_from": T0 + timedelta(days=1),
                "statement": "Always re-run the visible tests after the last edit, then finish.",
            }
        )
        await store.supersede(old.item_id, new)
        assert (await store.get(old.item_id)).status is MemoryStatus.SUPERSEDED
        with pytest.raises(MemoryStoreError):
            await store.supersede(old.item_id, new)

        query = RetrievalQuery(text="re-run visible tests before finishing", memory_types=(MemoryType.SEMANTIC,), k=1)
        live = await store.retrieve(query)
        assert [(i.item_id, i.version) for i in live.items] == [(new.item_id, 2)]
        late = await store.add(knowledge("Re-run visible tests before finishing, always.", src))  # after snapshot
        view = SnapshotMemoryView(store, snap.snapshot_id)
        pinned = await view.retrieve(query)
        assert [(i.item_id, i.version) for i in pinned.items] == [(old.item_id, 1)]  # identical conditions
        wide = await view.retrieve(query.model_copy(update={"k": 10}))
        assert {i.item_id for i in wide.items} <= {i for i, _ in snap.item_versions}
        assert late.item_id not in {i.item_id for i in wide.items} and new.item_id not in {
            i.item_id for i in wide.items
        }
        assert pinned.query.snapshot_id == snap.snapshot_id

        await store.retire(other.item_id, MemoryStatus.DEPRECATED, T0 + timedelta(days=2))
        broad = await store.retrieve(
            RetrievalQuery(text="read a file before editing", memory_types=(MemoryType.SEMANTIC,))
        )
        assert other.item_id not in {i.item_id for i in broad.items}

        async with engine.connect() as conn:
            logs = (
                await conn.execute(
                    text(
                        "SELECT id::text, snapshot_id::text, item_ids::text[], scores"
                        " FROM core.retrieval_logs ORDER BY created_at"
                    )
                )
            ).all()
            audit = (
                (
                    await conn.execute(
                        text("SELECT action FROM audit.audit_log WHERE entity_type = 'memory_item' ORDER BY id")
                    )
                )
                .scalars()
                .all()
            )
        assert [r[0] for r in logs] == [live.retrieval_id, pinned.retrieval_id, wide.retrieval_id, broad.retrieval_id]
        assert logs[0][2] == [new.item_id] and logs[1][1] == snap.snapshot_id and logs[1][2] == [old.item_id]
        assert len(logs[0][3]) == 1 and 0 < logs[0][3][0] <= 1
        assert audit == ["memory_item.superseded", "memory_item.deprecated"]

    run(pg_db, body)


def test_duplicates_reinforce_instead_of_repeating(pg_db: DbSettings) -> None:
    async def body(engine: AsyncEngine) -> None:
        a, b = await stored(engine, ["repo00-t00", "repo00-t01"])
        store = memory_store(engine)
        statement = "Re-run the visible tests after the final edit before finishing."
        first = await store.add(knowledge(statement, [(ProvenanceSource.TRAJECTORY, a.trajectory_id)]))
        exact = await store.add(knowledge("  " + statement.upper(), [(ProvenanceSource.TRAJECTORY, b.trajectory_id)]))
        assert not exact.created and exact.duplicate_of == first.item_id and exact.similarity == 1.0
        near = await store.add(knowledge(statement + "!", [(ProvenanceSource.TRAJECTORY, b.trajectory_id)]))
        assert near.duplicate_of == first.item_id
        distinct = await store.add(
            knowledge("Read a file before editing it.", [(ProvenanceSource.TRAJECTORY, a.trajectory_id)])
        )
        assert distinct.created
        trace = await store.trace(first.item_id)
        assert trace.trajectory_ids == {a.trajectory_id, b.trajectory_id}
        async with engine.connect() as conn:
            relations = (
                await conn.execute(
                    text("SELECT relation, source_id FROM core.provenance_links WHERE item_id = :i ORDER BY relation"),
                    {"i": first.item_id},
                )
            ).all()
        assert relations == [("derived_from", a.trajectory_id), ("supports", b.trajectory_id)]

    run(pg_db, body)


def test_reindex_rebuilds_the_vector_index_from_postgres(pg_db: DbSettings) -> None:
    async def body(engine: AsyncEngine) -> None:
        (t,) = await stored(engine, ["repo00-t00"])
        src = [(ProvenanceSource.TRAJECTORY, t.trajectory_id)]
        store = memory_store(engine)
        added = await store.add(knowledge("Re-run the visible tests after the final edit.", src))
        fresh: MemoryStore = memory_store(engine)  # a new, empty index: e.g. Qdrant volume lost
        query = RetrievalQuery(text="visible tests after the final edit", memory_types=(MemoryType.SEMANTIC,))
        assert (await fresh.retrieve(query)).items == ()
        assert (await fresh.reindex())["semantic"] == 1
        assert [i.item_id for i in (await fresh.retrieve(query)).items] == [added.item_id]

    run(pg_db, body)


def test_memory_guards_in_the_database(pg_db: DbSettings) -> None:
    async def body(engine: AsyncEngine) -> None:
        (t,) = await stored(engine, ["repo00-t00"])
        store = memory_store(engine)
        item = (await store.add(knowledge("A lesson.", [(ProvenanceSource.TRAJECTORY, t.trajectory_id)]))).item_id
        ins = (
            "INSERT INTO core.memory_items (id, lineage_id, version, memory_type, confidence, created_by, valid_from,"
            " content_hash, text, payload{extra}) VALUES ('{id}', '{lineage}', {version}, 'semantic', 0.5, 't', now(),"
            " 'sha256:x', 'x', '{{}}'{extra_values})"
        )
        orphan = new_id()
        await expect_error(
            engine,
            ins.format(id=orphan, lineage=orphan, version=1, extra="", extra_values=""),
            "EV002",
            "no provenance",
        )
        gap = new_id()
        await expect_error(
            engine, ins.format(id=gap, lineage=gap, version=2, extra="", extra_values=""), "EV002", "must supersede"
        )
        await expect_error(
            engine,
            ins.format(id=new_id(), lineage=new_id(), version=2, extra=", supersedes", extra_values=f", '{item}'"),
            "EV002",
            "same lineage",
        )
        await expect_error(engine, f"UPDATE core.memory_items SET text = 'y' WHERE id = '{item}'", "EV001", "immutable")
        await expect_error(engine, f"DELETE FROM core.memory_items WHERE id = '{item}'", "EV001", "immutable")
        await expect_error(
            engine,
            f"INSERT INTO core.provenance_links (item_id, source_type, source_id, relation)"
            f" VALUES ('{item}', 'experience', '{new_id()}', 'supports')",
            "EV002",
            "does not exist",
        )
        await expect_error(
            engine,
            "INSERT INTO core.retrieval_logs (id, query_text, memory_types, k, min_score, embedder, item_ids, scores)"
            f" VALUES ('{new_id()}', 'q', ARRAY['semantic'], 1, 0, 'e', ARRAY['{new_id()}'::uuid], ARRAY[0.5])",
            "EV002",
            "unknown memory item",
        )
        await store.retire(item, MemoryStatus.EXPIRED, T0 + timedelta(days=1))
        await expect_error(
            engine, f"UPDATE core.memory_items SET status = 'active' WHERE id = '{item}'", "EV001", "is expired"
        )

    run(pg_db, body)


def test_only_the_eval_role_settles_hypotheses(pg_db: DbSettings) -> None:
    async def setup(engine: AsyncEngine) -> None:
        (t,) = await stored(engine, ["repo00-t00"])
        await ExperienceStore(engine).record(await Analyzer().report(t, False))

    run(pg_db, setup)

    async def roles() -> None:
        learner = make_engine(pg_db, assume_role=LEARNER_ROLE)
        evaluator = make_engine(pg_db, assume_role=EVAL_ROLE)
        try:
            (first, *_) = await ExperienceStore(learner).find()
            with pytest.raises(DBAPIError) as info:
                await ExperienceStore(learner).set_status(first.experience.experience_id, HypothesisStatus.SUPPORTED)
            assert sqlstate(info.value) == "42501"
            await ExperienceStore(evaluator).set_status(first.experience.experience_id, HypothesisStatus.SUPPORTED)
            with pytest.raises(DBAPIError) as info:
                await ExperienceStore(evaluator).set_status(first.experience.experience_id, HypothesisStatus.REFUTED)
            assert sqlstate(info.value) == "EV001"
            (again, *_) = await ExperienceStore(learner).find()
            assert again.experience.status is HypothesisStatus.SUPPORTED
            # the learner can still do its job: read experiences, write memory with provenance, retrieve
            store = memory_store(learner)
            added = await store.add(
                knowledge("Learner lesson.", [(ProvenanceSource.EXPERIENCE, again.experience.experience_id)])
            )
            assert added.created
            await store.retrieve(RetrievalQuery(text="learner lesson", memory_types=(MemoryType.SEMANTIC,)))
        finally:
            await learner.dispose()
            await evaluator.dispose()

    asyncio.run(roles())


def test_experiments_never_share_memory_clusters_or_skills(pg_db: DbSettings) -> None:
    """B1 and B2 run against one database: each experiment's learning must be invisible to the other."""

    async def body(engine: AsyncEngine) -> None:
        artifacts = tracking_store()
        runs: dict[str, list[Trajectory]] = {"exp-a": [], "exp-b": []}
        for scope in runs:
            for task in ("repo00-t00", "repo00-t01", "repo01-t00"):
                t = sample_trajectory(artifacts, task_id=task, experiment_id=scope)
                await TrajectoryStore(engine).save(t, artifacts.records.values())
                runs[scope].append(t)
        experiences = ExperienceStore(engine)
        store = memory_store(engine)
        for t in runs["exp-a"] + runs["exp-b"]:
            await experiences.record(await Analyzer().report(t, False))
        assert (await experiences.cluster(store.embedder, scope="exp-a")).assigned == 6
        assert (await experiences.cluster(store.embedder)).assigned == 0  # unscoped: no such runs
        result_b = await experiences.cluster(store.embedder, scope="exp-b")
        assert result_b.assigned == 6 and len(result_b.new_clusters) == 2  # b founds its own clusters
        pa = await experiences.patterns(scope="exp-a")
        pb = await experiences.patterns(scope="exp-b")
        assert len(pa) == len(pb) == 2 and not {p.cluster_id for p in pa} & {p.cluster_id for p in pb}
        assert all(set(p.trajectory_ids) <= {t.trajectory_id for t in runs["exp-a"]} for p in pa)

        a = await Consolidator(store, scope="exp-a").semantic(pa)
        b = await Consolidator(store, scope="exp-b").semantic(pb)
        assert len(a.created) == len(b.created) == 2  # same statements, but not deduplicated across experiments
        snap_a = await store.snapshot(scope="exp-a")
        assert {i for i, _ in snap_a.item_versions} == set(a.created)
        assert (await store.snapshot([])).item_count == 0

        skills = SkillStore(engine)
        await skills.propose(
            proposed_skill([(ProvenanceSource.TRAJECTORY, runs["exp-a"][0].trajectory_id)]), "t", "exp-a"
        )
        assert (await skills.snapshot("exp-b")).skills == ()

    run(pg_db, body)
