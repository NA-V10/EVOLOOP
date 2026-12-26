"""Vector index over memory items, backed by Qdrant (architecture.md section 4.5).

Postgres is the source of truth; Qdrant holds a derived index that :meth:`MemoryStore.reindex` can rebuild at any
time. One collection per (memory type, embedder), so vectors of different embedders never mix. Every item version
is indexed with its status in the payload: ordinary retrieval sees only active items, snapshot retrieval sees exactly
the snapshot's item versions whatever their status is now.

Connection settings come from the environment only (``EVOLOOP_QDRANT_URL``, ``EVOLOOP_QDRANT_API_KEY``); the key is
a :class:`pydantic.SecretStr` and never appears in reprs or errors. Tests use the client's in-process mode
(``location=":memory:"``), which needs no server.
"""

from __future__ import annotations

import os
import re
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from pydantic import SecretStr
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qm

from evoloop.contracts.enums import MemoryStatus, MemoryType

DEFAULT_URL = "http://127.0.0.1:56333"


class VectorConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class QdrantSettings:
    url: str
    api_key: SecretStr | None = field(default=None, repr=False)
    prefix: str = "evoloop"
    """Collection-name prefix (``EVOLOOP_QDRANT_PREFIX``): separate deployments or tests share one server safely."""

    def __repr__(self) -> str:
        return f"QdrantSettings({self.url}, api_key={'set' if self.api_key else 'unset'})"

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> QdrantSettings:
        e = dict(os.environ) if env is None else env
        url = e.get("EVOLOOP_QDRANT_URL") or DEFAULT_URL
        key = e.get("EVOLOOP_QDRANT_API_KEY")
        prefix = e.get("EVOLOOP_QDRANT_PREFIX") or "evoloop"
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,40}", prefix):
            raise VectorConfigError("EVOLOOP_QDRANT_PREFIX must be lowercase letters, digits and dashes")
        settings = cls(url, SecretStr(key) if key else None, prefix)
        if not settings.loopback:
            if not url.startswith("https://"):
                raise VectorConfigError("a non-local Qdrant must be reached over https")
            if not key:
                raise VectorConfigError("EVOLOOP_QDRANT_API_KEY is required for a non-local Qdrant")
        return settings

    @property
    def loopback(self) -> bool:
        host = urlsplit(self.url).hostname or ""
        return host in ("127.0.0.1", "localhost", "::1")

    def client(self) -> AsyncQdrantClient:
        key = None if self.api_key is None else self.api_key.get_secret_value()
        https = self.url.startswith("https://")
        with warnings.catch_warnings():
            if self.loopback and not https:
                # Plain http only to a loopback address (docker-compose binds 127.0.0.1): the key never leaves the
                # machine. Anything else must use https (from_env refuses it).
                warnings.filterwarnings("ignore", message="Api key is used with an insecure connection")
            return AsyncQdrantClient(url=self.url, api_key=key, https=https, timeout=10)


@dataclass(frozen=True)
class IndexedPoint:
    item_id: str
    memory_type: MemoryType
    lineage_id: str
    version: int
    status: MemoryStatus
    labels: tuple[str, ...]
    vector: Sequence[float]


@dataclass(frozen=True)
class Hit:
    item_id: str
    memory_type: MemoryType
    score: float


def label(key: str, value: str) -> str:
    return f"{key}={value}"


class QdrantIndex:
    def __init__(
        self,
        client: AsyncQdrantClient,
        embedder_id: str,
        dim: int,
        prefix: str = "evoloop",
        *,
        payload_indexes: bool = True,
    ) -> None:
        """``payload_indexes=False`` for the in-process client, which has none (filters still work, unindexed)."""
        self.client = client
        self.payload_indexes = payload_indexes
        self.embedder_id = embedder_id
        self.dim = dim
        self.prefix = prefix
        self._ready: set[str] = set()

    def collection(self, memory_type: MemoryType) -> str:
        return f"{self.prefix}-{memory_type.value}-{self.embedder_id}"

    async def ensure(self, memory_type: MemoryType) -> str:
        name = self.collection(memory_type)
        if name in self._ready:
            return name
        if not await self.client.collection_exists(name):
            await self.client.create_collection(
                name, vectors_config=qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE)
            )
            for key in ("status", "labels", "lineage_id") if self.payload_indexes else ():
                await self.client.create_payload_index(name, key, qm.PayloadSchemaType.KEYWORD)
        self._ready.add(name)
        return name

    async def drop(self, memory_type: MemoryType) -> None:
        name = self.collection(memory_type)
        self._ready.discard(name)
        if await self.client.collection_exists(name):
            await self.client.delete_collection(name)

    async def upsert(self, points: Iterable[IndexedPoint]) -> None:
        by_type: dict[MemoryType, list[qm.PointStruct]] = {}
        for p in points:
            if len(p.vector) != self.dim:
                raise ValueError(f"vector has {len(p.vector)} dimensions, the index {self.dim}")
            payload: dict[str, Any] = {
                "memory_type": p.memory_type.value,
                "lineage_id": p.lineage_id,
                "version": p.version,
                "status": p.status.value,
                "labels": list(p.labels),
            }
            by_type.setdefault(p.memory_type, []).append(
                qm.PointStruct(id=p.item_id, vector=list(p.vector), payload=payload)
            )
        for memory_type, structs in by_type.items():
            name = await self.ensure(memory_type)
            await self.client.upsert(name, points=structs, wait=True)

    async def set_status(self, memory_type: MemoryType, item_ids: Sequence[str], status: MemoryStatus) -> None:
        if item_ids:
            name = await self.ensure(memory_type)
            await self.client.set_payload(name, {"status": status.value}, points=list(item_ids), wait=True)

    async def search(
        self,
        memory_type: MemoryType,
        vector: Sequence[float],
        limit: int,
        *,
        labels: Sequence[str] = (),
        only_ids: Sequence[str] | None = None,
    ) -> list[Hit]:
        """Nearest items by cosine similarity. ``only_ids`` (a snapshot) replaces the active-status filter."""
        if only_ids is not None and not only_ids:
            return []
        name = await self.ensure(memory_type)
        must: list[qm.Condition] = [qm.FieldCondition(key="labels", match=qm.MatchValue(value=v)) for v in labels]
        if only_ids is None:
            must.append(qm.FieldCondition(key="status", match=qm.MatchValue(value=MemoryStatus.ACTIVE.value)))
        else:
            must.append(qm.HasIdCondition(has_id=list(only_ids)))
        response = await self.client.query_points(
            name, query=list(vector), query_filter=qm.Filter(must=must), limit=limit, with_payload=False
        )
        return [Hit(str(p.id), memory_type, float(p.score)) for p in response.points]

    async def count(self, memory_type: MemoryType) -> int:
        name = await self.ensure(memory_type)
        return (await self.client.count(name, exact=True)).count
