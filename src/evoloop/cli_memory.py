"""CLI commands for the learning plane's analysis and memory (M3).

``evoloop analyze [TRAJECTORY_ID ...]``   analyze train/skill-trial trajectories (default: every unanalyzed one),
                                          record their experiences and write one episodic memory item each
``evoloop experiences stats``             failures and inefficiencies by category and attribution
``evoloop memory consolidate``            cluster experiences; recurring patterns become semantic knowledge
``evoloop memory search TEXT``            retrieve (always logged); ``--snapshot`` pins it to a frozen snapshot
``evoloop memory snapshot``               freeze the active item versions
``evoloop memory trace ITEM_ID``          provenance of an item back to its trajectories
``evoloop memory reindex``                rebuild the Qdrant index from Postgres

All commands connect as ``evoloop_learner`` by default. Pilot trajectories are refused (ADR-017); sealed ones are not
reachable from this role at all. Qdrant settings come from ``EVOLOOP_QDRANT_URL``/``EVOLOOP_QDRANT_API_KEY``.
"""

from __future__ import annotations

import argparse
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.analysis.analyzer import LEARNABLE, AnalysisRefusedError, Analyzer
from evoloop.analysis.store import CLUSTER_THRESHOLD, ExperienceStore
from evoloop.cli_db import DbCliError, add_db_role_arg, artifact_root, engine_for
from evoloop.contracts.enums import MemoryType
from evoloop.contracts.memory import RetrievalQuery
from evoloop.memory.consolidation import Consolidator
from evoloop.memory.embedding import HashingEmbedder
from evoloop.memory.store import MemoryStore, MemoryStoreError
from evoloop.memory.vector import QdrantIndex, QdrantSettings, VectorConfigError
from evoloop.trajectory.artifacts import LocalArtifactStore
from evoloop.trajectory.store import TrajectoryNotFoundError, TrajectoryQuery, TrajectoryStore


@dataclass
class Stack:
    engine: AsyncEngine
    memory: MemoryStore
    experiences: ExperienceStore
    trajectories: TrajectoryStore


@asynccontextmanager
async def stack(args: argparse.Namespace) -> AsyncIterator[Stack]:
    try:
        settings = QdrantSettings.from_env()
    except VectorConfigError as exc:
        raise DbCliError(str(exc)) from exc
    engine = engine_for(args.db_role)
    client = settings.client()
    embedder = HashingEmbedder()
    try:
        index = QdrantIndex(client, embedder.embedder_id, embedder.dim, settings.prefix)
        yield Stack(engine, MemoryStore(engine, index, embedder), ExperienceStore(engine), TrajectoryStore(engine))
    finally:
        await client.close()
        await engine.dispose()


async def _unanalyzed(s: Stack, limit: int) -> list[str]:
    ids: list[str] = []
    after = None
    while len(ids) < limit:
        page = await s.trajectories.list(TrajectoryQuery(purposes=LEARNABLE, after=after, limit=200))
        batch = [r.trajectory_id for r in page.rows]
        done = await s.experiences.analyzed(batch)
        ids += [t for t in batch if t not in done]
        if page.next_cursor is None:
            break
        after = page.next_cursor
    return ids[:limit]


async def analyze_command(args: argparse.Namespace) -> dict[str, object]:
    async with stack(args) as s:
        ids = list(args.trajectory_id) or await _unanalyzed(s, args.limit)
        analyzer = Analyzer(artifacts=LocalArtifactStore(artifact_root()))
        consolidator = Consolidator(s.memory)
        results = []
        for tid in ids:
            if tid in await s.experiences.analyzed([tid]):
                results.append({"trajectory_id": tid, "skipped": "already analyzed"})
                continue
            try:
                trajectory = await s.trajectories.get(tid)
                report = await analyzer.report(trajectory)
            except TrajectoryNotFoundError as exc:
                raise DbCliError(f"trajectory {exc} not found") from exc
            except AnalysisRefusedError as exc:
                results.append({"trajectory_id": tid, "refused": str(exc)})
                continue
            await s.experiences.record(report)
            episode = await consolidator.episodic(trajectory, report.experiences)
            results.append(
                {
                    "trajectory_id": tid,
                    "attribution": str(report.attribution),
                    "findings": [
                        {
                            "signal": d.signal,
                            "category": None if d.experience.category is None else str(d.experience.category),
                            "attribution": str(d.experience.attribution),
                        }
                        for d in report.diagnoses
                    ],
                    "episodic_item": episode.item_id,
                }
            )
        return {"analyzed": sum(1 for r in results if "findings" in r), "results": results}


async def experiences_command(args: argparse.Namespace) -> dict[str, object]:
    async with stack(args) as s:
        stats = await s.experiences.failure_stats()
        return {
            "stats": [
                {
                    "category": None if x.category is None else str(x.category),
                    "attribution": str(x.attribution),
                    "count": x.count,
                }
                for x in stats
            ]
        }


async def memory_command(args: argparse.Namespace) -> dict[str, object]:
    async with stack(args) as s:
        try:
            return await _memory(args, s)
        except MemoryStoreError as exc:
            raise DbCliError(str(exc)) from exc


async def _memory(args: argparse.Namespace, s: Stack) -> dict[str, object]:
    if args.memory_command == "consolidate":
        clustering = await s.experiences.cluster(s.memory.embedder, args.threshold)
        patterns = await s.experiences.patterns(args.min_members, args.min_tasks)
        result = await Consolidator(s.memory).semantic(patterns)
        return {
            "clustered": clustering.assigned,
            "new_clusters": len(clustering.new_clusters),
            "patterns": len(patterns),
            "created": list(result.created),
            "reinforced": list(result.reinforced),
            "skipped_without_lesson": list(result.skipped),
        }
    if args.memory_command == "search":
        types = tuple(MemoryType(t) for t in args.type) if args.type else tuple(MemoryType)
        filters = dict(f.split("=", 1) for f in args.filter or ())
        query = RetrievalQuery(
            text=args.text,
            memory_types=types,
            filters=filters,
            k=args.k,
            min_score=args.min_score,
            snapshot_id=args.snapshot,
        )
        found = await s.memory.retrieve(query)
        return {"retrieval_id": found.retrieval_id, "items": [i.model_dump(mode="json") for i in found.items]}
    if args.memory_command == "snapshot":
        snap = await s.memory.snapshot()
        return {"snapshot_id": snap.snapshot_id, "item_count": snap.item_count}
    if args.memory_command == "trace":
        trace = await s.memory.trace(args.item_id)
        return {
            "item_id": trace.item_id,
            "trajectories": sorted(trace.trajectory_ids),
            "experiences": sorted(trace.experience_ids),
            "clusters": sorted(trace.cluster_ids),
            "knowledge": sorted(trace.item_ids),
        }
    return {"reindexed": await s.memory.reindex()}


def add_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    an = sub.add_parser("analyze", help="analyze train/skill-trial trajectories into experiences and episodic memory")
    an.add_argument("trajectory_id", nargs="*", help="default: every unanalyzed train/skill-trial trajectory")
    an.add_argument("--limit", type=int, default=100)
    add_db_role_arg(an)

    ex = sub.add_parser("experiences", help="recorded experiences")
    exs = ex.add_subparsers(dest="exp_command", required=True)
    add_db_role_arg(exs.add_parser("stats", help="failures and inefficiencies by category and attribution"))

    mem = sub.add_parser("memory", help="memory consolidation, retrieval and maintenance")
    mems = mem.add_subparsers(dest="memory_command", required=True)
    co = mems.add_parser("consolidate", help="cluster experiences; recurring patterns become semantic knowledge")
    co.add_argument("--threshold", type=float, default=CLUSTER_THRESHOLD)
    co.add_argument("--min-members", type=int, default=3)
    co.add_argument("--min-tasks", type=int, default=2)
    se = mems.add_parser("search", help="retrieve memory items (logged)")
    se.add_argument("text")
    se.add_argument("--type", action="append", choices=[t.value for t in MemoryType])
    se.add_argument("--filter", action="append", help="key=value label, e.g. category=test_interpretation")
    se.add_argument("--k", type=int, default=5)
    se.add_argument("--min-score", type=float, default=0.0)
    se.add_argument("--snapshot", help="retrieve only from this frozen snapshot")
    mems.add_parser("snapshot", help="freeze the active item versions")
    tr = mems.add_parser("trace", help="provenance of an item back to trajectories")
    tr.add_argument("item_id")
    mems.add_parser("reindex", help="rebuild the vector index from Postgres")
    for p in (co, se, tr, *(mems.choices[n] for n in ("snapshot", "reindex"))):
        add_db_role_arg(p)
