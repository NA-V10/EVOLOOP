"""Deterministic scripted model provider for tests (M0-T13).

Two modes:
* ``sequential``: the n-th call returns the n-th rule; running past the end raises FakeScriptExhaustedError.
* ``match``: the first rule whose ``when_contains`` occurs in the last user message (or which has no condition)
  answers. The response depends only on the script and the request.

Token usage is a deterministic function of the text (ceil(utf-8 bytes / 4)), so costs are reproducible.
"""

from __future__ import annotations

import json
import math
from typing import Literal

from pydantic import Field

from evoloop.contracts.base import Contract
from evoloop.contracts.model import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ModelConfig,
    ToolCallRequest,
    Usage,
)
from evoloop.runtime.providers.pricing import compute_cost_usd


class FakeScriptExhaustedError(RuntimeError):
    pass


class NoMatchingRuleError(LookupError):
    pass


class ProviderConfigError(ValueError):
    pass


class FakeRule(Contract):
    when_contains: str | None = None
    content: str = ""
    tool_calls: tuple[ToolCallRequest, ...] = ()
    finish_reason: Literal["stop", "tool_calls", "length", "error"] = "stop"


class FakeScript(Contract):
    mode: Literal["sequential", "match"] = "sequential"
    rules: tuple[FakeRule, ...] = Field(min_length=1)
    model_id_reported: str = "fake-deterministic-1"
    latency_ms: float = 0.0


def count_tokens(text: str) -> int:
    return math.ceil(len(text.encode("utf-8")) / 4)


class FakeProvider:
    def __init__(self, script: FakeScript, model_config: ModelConfig) -> None:
        if model_config.provider != "fake":
            raise ProviderConfigError("FakeProvider requires a model config with provider='fake'")
        self._script = script
        self._config = model_config
        self._config_hash = model_config.content_hash()
        self._cursor = 0
        self.calls: list[ChatRequest] = []

    def _pick(self, request: ChatRequest) -> FakeRule:
        if self._script.mode == "sequential":
            if self._cursor >= len(self._script.rules):
                raise FakeScriptExhaustedError(f"script exhausted after {self._cursor} calls")
            rule = self._script.rules[self._cursor]
            self._cursor += 1
            return rule
        last_user = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
        for rule in self._script.rules:
            if rule.when_contains is None or rule.when_contains in last_user:
                return rule
        raise NoMatchingRuleError("no fake rule matches the request")

    async def complete(self, request: ChatRequest) -> ChatResponse:
        if request.model_config_hash != self._config_hash:
            raise ProviderConfigError("request is routed to a different model config")
        self.calls.append(request)
        rule = self._pick(request)
        prompt_text = "".join(m.content for m in request.messages) + "".join(t.name for t in request.tools)
        completion_text = rule.content + "".join(
            tc.name + json.dumps(tc.arguments, sort_keys=True) for tc in rule.tool_calls
        )
        usage = Usage(prompt_tokens=count_tokens(prompt_text), completion_tokens=count_tokens(completion_text))
        return ChatResponse(
            model_id_reported=self._script.model_id_reported,
            message=ChatMessage(role="assistant", content=rule.content),
            tool_calls=rule.tool_calls,
            finish_reason=rule.finish_reason,
            usage=usage,
            latency_ms=self._script.latency_ms,
            cost_usd=compute_cost_usd(usage, self._config.pricing),
        )
