"""Module interfaces (architecture.md section 4.1). Implementations live in their own packages."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from evoloop.contracts.candidate import Candidate
from evoloop.contracts.enums import RunOutcome, StrategyArm
from evoloop.contracts.evaluation import EvaluationComparison, EvaluationRequest, VerifiedReward
from evoloop.contracts.events import TrajectoryEvent
from evoloop.contracts.experience import Experience
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.memory import MemoryItem, RetrievalQuery, RetrievalResult
from evoloop.contracts.meta import LearningContext, LearningPolicyRecord, StrategyChoice
from evoloop.contracts.model import ChatRequest, ChatResponse
from evoloop.contracts.task import ExecutionLimits, TaskSpec
from evoloop.contracts.trajectory import RunResult, Trajectory


@runtime_checkable
class ModelProvider(Protocol):
    async def complete(self, request: ChatRequest) -> ChatResponse: ...


@runtime_checkable
class ArtifactStore(Protocol):
    """Content-addressed, write-once blob store. ``put`` returns ``sha256:<hex>`` of the bytes."""

    def put(self, data: bytes, media_type: str = "application/octet-stream") -> str: ...

    def get(self, ref: str) -> bytes: ...


@runtime_checkable
class EventSink(Protocol):
    async def emit(self, event: TrajectoryEvent) -> None: ...

    async def finalize(self, outcome: RunOutcome) -> str:
        """Seal the trajectory and return its id."""
        ...


@runtime_checkable
class MemoryView(Protocol):
    """Read-only, snapshot-scoped memory access given to the agent runtime."""

    @property
    def snapshot_id(self) -> str | None: ...

    async def retrieve(self, query: RetrievalQuery) -> RetrievalResult: ...


@runtime_checkable
class AgentRuntime(Protocol):
    async def run(
        self,
        task: TaskSpec,
        harness: HarnessBundle,
        memory: MemoryView,
        limits: ExecutionLimits,
        sink: EventSink,
        seed: int,
    ) -> RunResult: ...


@runtime_checkable
class ExperienceAnalyzer(Protocol):
    async def analyze(self, trajectory: Trajectory) -> Sequence[Experience]: ...


@runtime_checkable
class MemoryStore(Protocol):
    async def retrieve(self, query: RetrievalQuery) -> RetrievalResult: ...

    async def upsert(self, item: MemoryItem) -> MemoryItem: ...


@runtime_checkable
class CandidateGenerator(Protocol):
    async def propose(
        self,
        parent: HarnessBundle,
        strategy: StrategyArm,
        context: LearningContext,
        experiences: Sequence[Experience],
    ) -> Sequence[Candidate]: ...


@runtime_checkable
class StrategySelector(Protocol):
    """REPO meta-policy. ``update`` accepts only a VerifiedReward, which only the evaluation plane can issue."""

    def select(self, context: LearningContext, generation: int) -> StrategyChoice: ...

    def update(self, choice: StrategyChoice, reward: VerifiedReward) -> LearningPolicyRecord: ...


@runtime_checkable
class Evaluator(Protocol):
    async def compare(self, request: EvaluationRequest) -> EvaluationComparison: ...


@runtime_checkable
class AgentRegistry(Protocol):
    """Immutable, content-addressed agent versions (implemented over Postgres in ``evoloop.registry.store``)."""

    async def register(self, bundle: HarnessBundle, parent_hash: str | None = None) -> str:
        """Store an immutable version; returns its content hash (idempotent)."""
        ...

    async def get(self, version_hash: str) -> HarnessBundle: ...

    async def parent_of(self, version_hash: str) -> str | None: ...
