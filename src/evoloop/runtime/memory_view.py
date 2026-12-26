"""MemoryView implementations available to the runtime without the learning plane."""

from __future__ import annotations

from evoloop.contracts.ids import new_id
from evoloop.contracts.memory import RetrievalQuery, RetrievalResult


class EmptyMemoryView:
    """No memory (B0, and every run whose harness has retrieval disabled)."""

    @property
    def snapshot_id(self) -> str | None:
        return None

    async def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        return RetrievalResult(retrieval_id=new_id("ret-"), query=query, items=())
