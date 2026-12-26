"""The memory store against the real Qdrant server (docker-compose): authentication, payload indexes, and the same
snapshot and status semantics as the in-process client."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import pytest
from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.contracts.enums import MemoryStatus, MemoryType, ProvenanceSource
from evoloop.contracts.memory import RetrievalQuery
from evoloop.db.engine import make_engine
from evoloop.db.settings import DbSettings
from evoloop.memory.embedding import HashingEmbedder
from evoloop.memory.store import MemoryStore
from evoloop.memory.vector import QdrantIndex
from tests.db_samples import register_basics
from tests.integration.test_memory_store import knowledge, stored
from tests.pg_support import requires_postgres
from tests.qdrant_support import collection_prefix, qdrant_settings, requires_qdrant

pytestmark = [*requires_qdrant, *requires_postgres]


def test_server_refuses_requests_without_the_api_key() -> None:
    settings = qdrant_settings()
    assert settings is not None

    async def main() -> None:
        client = AsyncQdrantClient(url=settings.url, https=False, timeout=5)
        try:
            with pytest.raises(Exception, match=r"401|nauthori|nvalid api"):
                await client.get_collections()
        finally:
            await client.close()

    asyncio.run(main())


def test_memory_store_on_the_server(pg_db: DbSettings) -> None:
    settings = qdrant_settings()
    assert settings is not None
    embedder = HashingEmbedder()

    async def main() -> None:
        engine: AsyncEngine = make_engine(pg_db)
        client = settings.client()
        index = QdrantIndex(client, embedder.embedder_id, embedder.dim, prefix=collection_prefix())
        try:
            await register_basics(engine)
            (t,) = await stored(engine, ["repo00-t00"])
            store = MemoryStore(engine, index, embedder)
            src = [(ProvenanceSource.TRAJECTORY, t.trajectory_id)]
            kept = await store.add(knowledge("Re-run the visible tests after the final edit.", src))
            gone = await store.add(knowledge("Read a file before editing it.", src))
            snap = await store.snapshot()
            await store.retire(gone.item_id, MemoryStatus.EXPIRED, datetime(2027, 1, 1, tzinfo=UTC))
            query = RetrievalQuery(text="read a file before editing", memory_types=(MemoryType.SEMANTIC,), k=2)
            live = await store.retrieve(query)
            assert gone.item_id not in {i.item_id for i in live.items}
            pinned = await store.retrieve(query.model_copy(update={"snapshot_id": snap.snapshot_id}))
            assert {i.item_id for i in pinned.items} == {kept.item_id, gone.item_id}
            assert (await store.reindex([MemoryType.SEMANTIC]))["semantic"] == 2
            assert await index.count(MemoryType.SEMANTIC) == 2
        finally:
            for memory_type in MemoryType:
                await index.drop(memory_type)
            await client.close()
            await engine.dispose()

    asyncio.run(main())
