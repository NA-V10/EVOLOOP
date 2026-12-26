"""Record and replay model responses keyed by request content hash.

``RecordingProvider`` wraps any provider and appends (request hash, response) to a JSONL file. ``ReplayProvider``
replays them without calling the provider again, in one of two modes:

* ``strict``: responses are served only for byte-identical requests (in recorded order per hash). A request that
  was never recorded is an error. Right for fully deterministic inputs (fake sandbox, unit tests).
* ``sequential``: the i-th request gets the i-th recorded response. Requests whose hash differs from the recorded
  one are listed in ``divergences`` rather than rejected. Needed against the real sandbox, where tool output
  legitimately varies between runs (pytest prints wall-clock durations), so request hashes cannot match exactly.
  Running past the end of the recording is still an error.
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Literal

from evoloop.contracts.model import ChatRequest, ChatResponse
from evoloop.contracts.protocols import ModelProvider


class ReplayMissError(LookupError):
    pass


class RecordingProvider:
    def __init__(self, inner: ModelProvider, path: Path) -> None:
        self._inner = inner
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    async def complete(self, request: ChatRequest) -> ChatResponse:
        response = await self._inner.complete(request)
        record = {"request_hash": request.content_hash(), "response": response.model_dump(mode="json")}
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
        return response


class ReplayProvider:
    def __init__(self, path: Path, mode: Literal["strict", "sequential"] = "strict") -> None:
        self.mode = mode
        self._records: list[tuple[str, ChatResponse]] = []
        self._queues: dict[str, deque[ChatResponse]] = defaultdict(deque)
        self._cursor = 0
        self.divergences: list[int] = []
        """Sequential mode: indices of requests whose hash differed from the recorded request."""
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    response = ChatResponse.model_validate(rec["response"])
                    self._records.append((rec["request_hash"], response))
                    self._queues[rec["request_hash"]].append(response)

    async def complete(self, request: ChatRequest) -> ChatResponse:
        digest = request.content_hash()
        if self.mode == "sequential":
            if self._cursor >= len(self._records):
                raise ReplayMissError(f"recording exhausted after {self._cursor} requests")
            recorded_hash, response = self._records[self._cursor]
            if recorded_hash != digest:
                self.divergences.append(self._cursor)
            self._cursor += 1
            return response
        queue = self._queues.get(digest)
        if not queue:
            raise ReplayMissError(f"no recorded response for request {digest}")
        return queue.popleft()

    @property
    def remaining(self) -> int:
        if self.mode == "sequential":
            return len(self._records) - self._cursor
        return sum(len(q) for q in self._queues.values())
