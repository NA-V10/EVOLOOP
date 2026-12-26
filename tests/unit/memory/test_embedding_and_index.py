"""Hashing embedder and Qdrant index (in-process client: no server)."""

from __future__ import annotations

import asyncio
import math

import pytest
from hypothesis import given
from hypothesis import strategies as st
from qdrant_client import AsyncQdrantClient

from evoloop.contracts.enums import MemoryStatus, MemoryType
from evoloop.memory.embedding import Embedder, HashingEmbedder, cosine
from evoloop.memory.vector import IndexedPoint, QdrantIndex, QdrantSettings, VectorConfigError, label

EMB = HashingEmbedder()


def test_embedder_is_deterministic_normalised_and_versioned() -> None:
    assert isinstance(EMB, Embedder)
    assert EMB.embedder_id == "hashing-v1-384"
    a, b = EMB.embed(["Re-run the visible tests", "Re-run the visible tests"])
    assert a == b and len(a) == 384
    assert math.isclose(math.sqrt(sum(x * x for x in a)), 1.0)
    assert EMB.embed_one("!!! ...") == [0.0] * 384


def test_embedder_ranks_lexical_neighbours_closer() -> None:
    q = EMB.embed_one("finish while visible tests fail")
    near = EMB.embed_one("do not finish while the visible tests fail")
    far = EMB.embed_one("read a file before editing it")
    assert cosine(q, near) > 0.6 > cosine(q, far)


@given(st.text(max_size=200))
def test_embedding_norm_is_one_or_zero(text: str) -> None:
    v = EMB.embed_one(text)
    norm = math.sqrt(sum(x * x for x in v))
    assert math.isclose(norm, 1.0, abs_tol=1e-9) or norm == 0.0


def test_settings_never_reveal_the_key_and_require_it_off_loopback() -> None:
    s = QdrantSettings.from_env({"EVOLOOP_QDRANT_URL": "http://127.0.0.1:56333", "EVOLOOP_QDRANT_API_KEY": "k-123"})
    assert "k-123" not in repr(s) and "k-123" not in str(s)
    with pytest.raises(VectorConfigError, match="API_KEY"):
        QdrantSettings.from_env({"EVOLOOP_QDRANT_URL": "https://qdrant.example.invalid"})
    with pytest.raises(VectorConfigError, match="https"):
        QdrantSettings.from_env({"EVOLOOP_QDRANT_URL": "http://qdrant.example.invalid", "EVOLOOP_QDRANT_API_KEY": "x"})
    with pytest.raises(VectorConfigError, match="https"):  # a look-alike host is not loopback
        QdrantSettings.from_env(
            {"EVOLOOP_QDRANT_URL": "http://127.0.0.1.example.invalid", "EVOLOOP_QDRANT_API_KEY": "k"}
        )
    assert QdrantSettings.from_env({}).loopback


def point(
    item_id: str, text: str, status: MemoryStatus = MemoryStatus.ACTIVE, labels: tuple[str, ...] = ()
) -> IndexedPoint:
    return IndexedPoint(item_id, MemoryType.SEMANTIC, item_id, 1, status, labels, EMB.embed_one(text))


IDS = [f"00000000-0000-7000-8000-00000000000{i}" for i in range(4)]


def test_index_filters_status_labels_and_snapshot_ids() -> None:
    async def main() -> None:
        index = QdrantIndex(AsyncQdrantClient(location=":memory:"), EMB.embedder_id, EMB.dim, payload_indexes=False)
        await index.upsert(
            [
                point(
                    IDS[0], "re-run visible tests before finishing", labels=(label("category", "test_interpretation"),)
                ),
                point(IDS[1], "re-run the visible tests before you finish", MemoryStatus.SUPERSEDED),
                point(IDS[2], "read files before editing them", labels=(label("category", "repo_understanding"),)),
            ]
        )
        q = EMB.embed_one("visible tests before finishing")
        active = await index.search(MemoryType.SEMANTIC, q, 5)
        assert active[0].item_id == IDS[0] and IDS[1] not in {h.item_id for h in active}
        filtered = await index.search(MemoryType.SEMANTIC, q, 5, labels=[label("category", "repo_understanding")])
        assert [h.item_id for h in filtered] == [IDS[2]]
        pinned = await index.search(MemoryType.SEMANTIC, q, 5, only_ids=[IDS[1]])
        assert [h.item_id for h in pinned] == [IDS[1]]  # a snapshot sees its versions whatever their status now
        assert await index.search(MemoryType.SEMANTIC, q, 5, only_ids=[]) == []
        await index.set_status(MemoryType.SEMANTIC, [IDS[0]], MemoryStatus.DEPRECATED)
        assert IDS[0] not in {h.item_id for h in await index.search(MemoryType.SEMANTIC, q, 5)}
        assert await index.search(MemoryType.EPISODIC, q, 5) == []
        assert await index.count(MemoryType.SEMANTIC) == 3
        with pytest.raises(ValueError, match="dimensions"):
            await index.upsert([IndexedPoint(IDS[3], MemoryType.SEMANTIC, IDS[3], 1, MemoryStatus.ACTIVE, (), [1.0])])

    asyncio.run(main())


def test_collections_are_per_type_and_embedder() -> None:
    index = QdrantIndex(AsyncQdrantClient(location=":memory:"), "hashing-v1-384", 384)
    other = QdrantIndex(AsyncQdrantClient(location=":memory:"), "learned-v2-768", 768)
    assert index.collection(MemoryType.SEMANTIC) == "evoloop-semantic-hashing-v1-384"
    assert index.collection(MemoryType.SEMANTIC) != other.collection(MemoryType.SEMANTIC)
