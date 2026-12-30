"""Model-provider contracts: configuration, requests, responses, usage and pricing."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Self

from pydantic import (
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    StringConstraints,
    model_serializer,
    model_validator,
)

from evoloop.contracts.base import Contract
from evoloop.contracts.enums import Workload
from evoloop.contracts.ids import ContentHash, Identifier, NonNegFloat, NonNegInt, PosInt


class Pricing(Contract):
    """USD per million tokens. ``prompt_tokens`` in :class:`Usage` include cached tokens."""

    version: Identifier
    usd_per_mtok_prompt: NonNegFloat
    usd_per_mtok_completion: NonNegFloat
    usd_per_mtok_cached: NonNegFloat = 0.0


class ModelConfig(Contract):
    schema_version: Literal["model/1"] = "model/1"
    workload: Workload
    provider: Literal["openai_compatible", "fake", "replay"]
    model_id: Annotated[str, StringConstraints(min_length=1, max_length=200)]
    base_url: str | None = None
    temperature: Annotated[float, Field(ge=0.0, le=2.0)] | None = 0.0
    """None: do not send a temperature (some models accept only their default)."""
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high"] | None = None
    """None: do not send it (provider default). Part of the config hash, so runs at different efforts never mix."""
    top_p: Annotated[float, Field(gt=0.0, le=1.0)] | None = None
    max_output_tokens: PosInt = 4096
    seed: int | None = None
    strict_tools: bool = False
    """Ask the provider to enforce the tool schemas (``strict``). Only for providers and models that support it."""
    pricing: Pricing

    @model_serializer(mode="wrap")
    def _omit_default_strict_tools(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Left out when off, so that configs recorded before the field existed keep their content hash (ADR-031)."""
        data: dict[str, Any] = handler(self)
        if not self.strict_tools:
            data.pop("strict_tools", None)
        return data


class ToolSchema(Contract):
    """Tool definition offered to the model (JSON Schema parameters)."""

    name: Identifier
    description: Annotated[str, StringConstraints(max_length=2_000)]
    parameters: dict[str, Any]


class ToolCallRequest(Contract):
    """A tool call as emitted by the model. ``arguments`` is None when the model emitted unparseable JSON."""

    call_id: Identifier
    name: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    arguments: dict[str, JsonValue] | None


class ChatMessage(Contract):
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_call_id: Identifier | None = None
    name: Identifier | None = None
    tool_calls: tuple[ToolCallRequest, ...] = ()
    """Tool calls made in an assistant message (needed to replay the conversation to the provider)."""

    @model_validator(mode="after")
    def _roles(self) -> Self:
        if self.tool_calls and self.role != "assistant":
            raise ValueError("only assistant messages carry tool calls")
        if (self.role == "tool") != (self.tool_call_id is not None):
            raise ValueError("tool messages, and only tool messages, carry a tool_call_id")
        return self


class ChatRequest(Contract):
    workload: Workload
    model_config_hash: ContentHash
    messages: tuple[ChatMessage, ...] = Field(min_length=1)
    tools: tuple[ToolSchema, ...] = ()
    seed: int | None = None


class Usage(Contract):
    prompt_tokens: NonNegInt = 0
    completion_tokens: NonNegInt = 0
    cached_tokens: NonNegInt = 0
    reasoning_tokens: NonNegInt = 0
    """Counted within completion tokens; reasoning content itself is never stored."""

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.cached_tokens > self.prompt_tokens:
            raise ValueError("cached_tokens cannot exceed prompt_tokens")
        if self.reasoning_tokens > self.completion_tokens:
            raise ValueError("reasoning_tokens cannot exceed completion_tokens")
        return self

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
        )


class ChatResponse(Contract):
    model_id_reported: str
    """Model identifier as returned by the provider (drift detection, threat R3)."""
    message: ChatMessage
    tool_calls: tuple[ToolCallRequest, ...] = ()
    finish_reason: Literal["stop", "tool_calls", "length", "error"]
    usage: Usage
    latency_ms: NonNegFloat
    cost_usd: NonNegFloat

    @model_validator(mode="after")
    def _assistant_message(self) -> Self:
        if self.message.role != "assistant":
            raise ValueError("response message must have role 'assistant'")
        return self
