"""OpenAI-compatible chat-completions provider (OpenAI, vLLM, OpenRouter, Together, Ollama ``/v1``, ...).

* The API key is passed in by the caller; it is never part of ModelConfig, so it cannot reach configs or exports.
* Retries on 408/409/429/5xx and transport errors with bounded exponential backoff; other errors are not retried.
* Provider "reasoning" content is discarded; only reasoning token counts are kept.
* Cost is computed from the config's pricing table (one accounting path for every provider).
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx

from evoloop.contracts.ids import new_id
from evoloop.contracts.model import ChatMessage, ChatRequest, ChatResponse, ModelConfig, ToolCallRequest, Usage
from evoloop.runtime.providers.errors import ProviderError
from evoloop.runtime.providers.pricing import compute_cost_usd

RETRIABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})


def to_wire_messages(messages: tuple[ChatMessage, ...]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        msg: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.role == "tool":
            msg["tool_call_id"] = m.tool_call_id
        if m.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.call_id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments or {}, ensure_ascii=False)},
                }
                for tc in m.tool_calls
            ]
        out.append(msg)
    return out


def build_payload(config: ModelConfig, request: ChatRequest) -> dict[str, Any]:
    payload: dict[str, Any] = {"model": config.model_id, "messages": to_wire_messages(request.messages)}
    if config.temperature is not None:
        payload["temperature"] = config.temperature
    if config.reasoning_effort is not None:
        payload["reasoning_effort"] = config.reasoning_effort
    # OpenAI's own API replaced max_tokens with max_completion_tokens (required by its newer models); other
    # OpenAI-compatible servers (vLLM, llama.cpp, Ollama) still use max_tokens.
    host = urlsplit(config.base_url or "").hostname or ""
    limit_key = "max_completion_tokens" if host == "api.openai.com" else "max_tokens"
    payload[limit_key] = config.max_output_tokens
    if config.top_p is not None:
        payload["top_p"] = config.top_p
    seed = request.seed if request.seed is not None else config.seed
    if seed is not None:
        payload["seed"] = seed
    if request.tools:
        payload["tools"] = [
            {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
            for t in request.tools
        ]
        payload["tool_choice"] = "auto"
    return payload


def _call_id(raw: Any) -> str:
    text = str(raw or "")
    ok = text and len(text) <= 128 and text[0].isalnum() and all(c.isalnum() or c in "._:-" for c in text)
    return text if ok else new_id("call-")


def parse_response(config: ModelConfig, body: dict[str, Any], latency_ms: float) -> ChatResponse:
    try:
        choice = body["choices"][0]
        message = choice.get("message") or {}
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError(f"malformed response: {str(body)[:300]}") from exc
    tool_calls = []
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments")
        args: dict[str, Any] | None
        try:
            parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            args = parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            args = None
        tool_calls.append(
            ToolCallRequest(call_id=_call_id(tc.get("id")), name=str(fn.get("name") or "?")[:128], arguments=args)
        )
    u = body.get("usage") or {}
    prompt = int(u.get("prompt_tokens") or 0)
    completion = int(u.get("completion_tokens") or 0)
    cached = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    reasoning = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    usage = Usage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        cached_tokens=min(cached, prompt),
        reasoning_tokens=min(reasoning, completion),
    )
    finish = choice.get("finish_reason")
    finish_reason: Literal["stop", "tool_calls", "length"] = (
        finish if finish in ("stop", "tool_calls", "length") else ("tool_calls" if tool_calls else "stop")
    )
    return ChatResponse(
        model_id_reported=str(body.get("model") or config.model_id),
        message=ChatMessage(role="assistant", content=str(message.get("content") or "")),
        tool_calls=tuple(tool_calls),
        finish_reason=finish_reason,
        usage=usage,
        latency_ms=latency_ms,
        cost_usd=compute_cost_usd(usage, config.pricing),
    )


class OpenAICompatibleProvider:
    def __init__(
        self,
        config: ModelConfig,
        api_key: str | None,
        *,
        client: httpx.AsyncClient | None = None,
        timeout_s: float = 300.0,
        max_attempts: int = 4,
        backoff_s: float = 2.0,
    ) -> None:
        if config.provider != "openai_compatible" or not config.base_url:
            raise ProviderError("OpenAICompatibleProvider needs provider='openai_compatible' and a base_url")
        self.config = config
        self._hash = config.content_hash()
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = client or httpx.AsyncClient(timeout=timeout_s)
        self._headers = headers
        self._url = config.base_url.rstrip("/") + "/chat/completions"
        self._attempts = max_attempts
        self._backoff = backoff_s

    async def complete(self, request: ChatRequest) -> ChatResponse:
        if request.model_config_hash != self._hash:
            raise ProviderError("request is routed to a different model config")
        payload = build_payload(self.config, request)
        last: ProviderError | None = None
        for attempt in range(self._attempts):
            if attempt:
                await asyncio.sleep(self._backoff * 2 ** (attempt - 1))
            start = time.monotonic()
            try:
                resp = await self._client.post(self._url, json=payload, headers=self._headers)
            except httpx.TransportError as exc:
                last = ProviderError(f"transport error: {type(exc).__name__}", retriable=True)
                continue
            latency = (time.monotonic() - start) * 1000
            if resp.status_code in RETRIABLE_STATUS:
                last = ProviderError(f"HTTP {resp.status_code}", retriable=True, status=resp.status_code)
                continue
            if resp.status_code >= 400:
                # The response body may echo request details; keep it short.
                raise ProviderError(f"HTTP {resp.status_code}: {resp.text[:1500]}", status=resp.status_code)
            try:
                body = resp.json()
            except ValueError as exc:
                raise ProviderError("response is not JSON") from exc
            return parse_response(self.config, body, latency)
        raise last if last is not None else ProviderError("no attempts were made")

    async def aclose(self) -> None:
        await self._client.aclose()
