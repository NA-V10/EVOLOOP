"""OpenAI-compatible provider (mock HTTP transport) and record/replay providers."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from evoloop.contracts.enums import Workload
from evoloop.contracts.model import ChatMessage, ChatRequest, ModelConfig, Pricing, ToolCallRequest, ToolSchema
from evoloop.contracts.protocols import ModelProvider
from evoloop.contracts.tools import TOOL_NAMES
from evoloop.runtime.providers.errors import ProviderError
from evoloop.runtime.providers.fake import FakeProvider, FakeRule, FakeScript
from evoloop.runtime.providers.openai_compat import OpenAICompatibleProvider, build_payload, strict_parameters
from evoloop.runtime.providers.replay import RecordingProvider, ReplayMissError, ReplayProvider
from evoloop.runtime.tools import tool_schemas
from tests.factories import coder_model

CFG = ModelConfig(
    workload=Workload.CODER,
    provider="openai_compatible",
    model_id="test-coder-1",
    base_url="https://llm.invalid/v1",
    temperature=0.0,
    max_output_tokens=512,
    seed=3,
    pricing=Pricing(version="t", usd_per_mtok_prompt=1.0, usd_per_mtok_completion=4.0, usd_per_mtok_cached=0.25),
)
KEY = "sk-test-key-not-real-1234567890"


def request(cfg: ModelConfig = CFG) -> ChatRequest:
    return ChatRequest(
        workload=Workload.CODER,
        model_config_hash=cfg.content_hash(),
        seed=11,
        messages=(
            ChatMessage(role="system", content="sys"),
            ChatMessage(role="user", content="fix it"),
            ChatMessage(
                role="assistant",
                content="",
                tool_calls=(
                    ToolCallRequest(call_id="c1", name="read_file", arguments={"path": "a.py", "rationale": "r"}),
                ),
            ),
            ChatMessage(role="tool", tool_call_id="c1", content="file body"),
        ),
        tools=(ToolSchema(name="read_file", description="Read", parameters={"type": "object"}),),
    )


def body(**overrides: Any) -> dict[str, Any]:
    b: dict[str, Any] = {
        "model": "test-coder-1-2026-12-01",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": "PRIVATE CHAIN OF THOUGHT",
                    "tool_calls": [
                        {
                            "id": "call_abc",
                            "type": "function",
                            "function": {"name": "run_tests", "arguments": '{"rationale": "verify"}'},
                        }
                    ],
                },
            }
        ],
        "usage": {
            "prompt_tokens": 1000,
            "completion_tokens": 200,
            "prompt_tokens_details": {"cached_tokens": 400},
            "completion_tokens_details": {"reasoning_tokens": 50},
        },
    }
    b.update(overrides)
    return b


def provider(handler: Any, **kw: Any) -> OpenAICompatibleProvider:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenAICompatibleProvider(CFG, KEY, client=client, backoff_s=0.0, **kw)


def test_request_wire_format_and_response_parsing() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json=body())

    resp = asyncio.run(provider(handler).complete(request()))
    sent = json.loads(seen[0].content)
    assert str(seen[0].url) == "https://llm.invalid/v1/chat/completions"
    assert seen[0].headers["authorization"] == f"Bearer {KEY}"
    assert sent["model"] == "test-coder-1" and sent["seed"] == 11 and sent["temperature"] == 0.0
    assert sent["max_tokens"] == 512 and sent["tool_choice"] == "auto"
    assert sent["tools"][0]["function"]["name"] == "read_file"
    assistant = sent["messages"][2]
    assert assistant["tool_calls"][0]["id"] == "c1"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"])["path"] == "a.py"
    assert sent["messages"][3] == {"role": "tool", "content": "file body", "tool_call_id": "c1"}
    assert resp.model_id_reported == "test-coder-1-2026-12-01"
    assert resp.tool_calls[0].name == "run_tests" and resp.tool_calls[0].arguments == {"rationale": "verify"}
    assert (resp.usage.prompt_tokens, resp.usage.cached_tokens, resp.usage.reasoning_tokens) == (1000, 400, 50)
    assert resp.cost_usd == pytest.approx((600 * 1.0 + 400 * 0.25 + 200 * 4.0) / 1e6)
    assert "PRIVATE" not in resp.model_dump_json()  # reasoning content is never stored


def test_malformed_tool_arguments_become_none() -> None:
    bad = body()
    bad["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "{not json"
    bad["choices"][0]["message"]["tool_calls"][0]["id"] = "bad id with spaces"
    resp = asyncio.run(provider(lambda r: httpx.Response(200, json=bad)).complete(request()))
    assert resp.tool_calls[0].arguments is None
    assert " " not in resp.tool_calls[0].call_id


def test_retries_then_succeeds() -> None:
    statuses = [429, 503]

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(statuses.pop(0)) if statuses else httpx.Response(200, json=body())

    resp = asyncio.run(provider(handler).complete(request()))
    assert resp.finish_reason == "tool_calls" and not statuses


def test_retries_exhausted_and_non_retriable() -> None:
    with pytest.raises(ProviderError, match="HTTP 503") as exc:
        asyncio.run(provider(lambda r: httpx.Response(503), max_attempts=2).complete(request()))
    assert exc.value.retriable
    with pytest.raises(ProviderError, match="HTTP 400") as exc2:
        asyncio.run(provider(lambda r: httpx.Response(400, text="bad request")).complete(request()))
    assert not exc2.value.retriable


def test_transport_errors_retried() -> None:
    calls = [0]

    def handler(req: httpx.Request) -> httpx.Response:
        calls[0] += 1
        if calls[0] == 1:
            raise httpx.ConnectError("boom")
        return httpx.Response(200, json=body())

    asyncio.run(provider(handler).complete(request()))
    assert calls[0] == 2


def test_errors_never_contain_the_api_key() -> None:
    with pytest.raises(ProviderError) as exc:
        asyncio.run(provider(lambda r: httpx.Response(401, text="unauthorized")).complete(request()))
    assert KEY not in str(exc.value)


def test_routing_and_config_checks() -> None:
    with pytest.raises(ProviderError, match="different model config"):
        asyncio.run(provider(lambda r: httpx.Response(200, json=body())).complete(request(coder_model())))
    with pytest.raises(ProviderError):
        OpenAICompatibleProvider(coder_model(), None)
    assert isinstance(provider(lambda r: httpx.Response(200)), ModelProvider)


def test_record_then_replay(tmp_path: Path) -> None:
    cfg = coder_model()
    fake = FakeProvider(FakeScript(rules=(FakeRule(content="one"), FakeRule(content="two"))), cfg)
    path = tmp_path / "rec.jsonl"
    rec = RecordingProvider(fake, path)
    req = ChatRequest(
        workload=Workload.CODER, model_config_hash=cfg.content_hash(), messages=(ChatMessage(role="user", content="x"),)
    )
    a = asyncio.run(rec.complete(req))
    b = asyncio.run(rec.complete(req))
    replay = ReplayProvider(path)
    assert replay.remaining == 2
    assert asyncio.run(replay.complete(req)) == a
    assert asyncio.run(replay.complete(req)) == b
    with pytest.raises(ReplayMissError):
        asyncio.run(replay.complete(req))
    other = req.model_copy(update={"messages": (ChatMessage(role="user", content="y"),)})
    with pytest.raises(ReplayMissError):
        asyncio.run(ReplayProvider(path).complete(other))


def test_sequential_replay_tolerates_divergent_inputs(tmp_path: Path) -> None:
    cfg = coder_model()
    path = tmp_path / "rec.jsonl"
    rec = RecordingProvider(FakeProvider(FakeScript(rules=(FakeRule(content="a"), FakeRule(content="b"))), cfg), path)
    req = ChatRequest(
        workload=Workload.CODER, model_config_hash=cfg.content_hash(), messages=(ChatMessage(role="user", content="x"),)
    )
    asyncio.run(rec.complete(req))
    asyncio.run(rec.complete(req))
    replay = ReplayProvider(path, mode="sequential")
    other = req.model_copy(update={"messages": (ChatMessage(role="user", content="y"),)})
    assert asyncio.run(replay.complete(req)).message.content == "a"
    assert asyncio.run(replay.complete(other)).message.content == "b"
    assert replay.divergences == [1] and replay.remaining == 0
    with pytest.raises(ReplayMissError, match="exhausted"):
        asyncio.run(replay.complete(req))


def test_openai_host_uses_max_completion_tokens_and_optional_temperature() -> None:
    official = CFG.model_copy(update={"base_url": "https://api.openai.com/v1", "temperature": None})
    payload = build_payload(official, request(official))
    assert payload["max_completion_tokens"] == 512 and "max_tokens" not in payload
    assert "temperature" not in payload and "reasoning_effort" not in payload
    assert build_payload(CFG, request())["max_tokens"] == 512
    effort = official.model_copy(update={"reasoning_effort": "none"})
    assert build_payload(effort, request(effort))["reasoning_effort"] == "none"


def test_luna_config_loads() -> None:
    from evoloop.experiments.catalog import load_yaml_contract
    from tests.factories import CONFIGS

    cfg = load_yaml_contract(CONFIGS / "models" / "openai-gpt-6-luna-coder.yaml", ModelConfig)
    assert cfg.model_id == "gpt-6-luna" and cfg.base_url == "https://api.openai.com/v1"
    assert cfg.pricing.usd_per_mtok_prompt > 0 and cfg.pricing.usd_per_mtok_completion > 0
    assert cfg.reasoning_effort == "none"


# ---- strict tool schemas (ADR-031) ----------------------------------------------------------------------------------
STRICT = CFG.model_copy(update={"strict_tools": True})


def agent_request(cfg: ModelConfig) -> ChatRequest:
    return request(cfg).model_copy(update={"tools": tool_schemas(TOOL_NAMES, {})})


def test_strict_tools_are_sent_only_when_configured() -> None:
    plain = build_payload(CFG, agent_request(CFG))["tools"]
    assert all("strict" not in t["function"] for t in plain)
    sent = {t["function"]["name"]: t["function"] for t in build_payload(STRICT, agent_request(STRICT))["tools"]}
    assert set(sent) == set(TOOL_NAMES)
    # skill inputs have free-form keys, which strict mode cannot express: that one tool stays as it was
    assert {name for name, f in sent.items() if not f.get("strict")} == {"invoke_skill"}
    for name, f in sent.items():
        assert next(iter(f["parameters"]["properties"])) == "rationale"
        if name != "invoke_skill":
            assert f["parameters"]["required"] == list(f["parameters"]["properties"])
            assert f["parameters"]["additionalProperties"] is False
    read = sent["read_file"]["parameters"]["properties"]
    assert read["path"]["type"] == "string" and read["end_line"]["type"] == ["integer", "null"]


@pytest.mark.parametrize(
    "parameters",
    [
        {"type": "object"},
        {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]},  # not closed
        {"type": "object", "properties": {"a": {"type": "array"}}, "additionalProperties": False},  # untyped items
        {
            "type": "object",
            "properties": {"a": {"type": "string", "enum": ["x"]}},  # an optional enum
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "a": {"type": "object", "properties": {"b": {"type": "string"}}, "additionalProperties": False}
            },
            "additionalProperties": False,
        },  # a nested optional key
    ],
)
def test_schemas_without_a_strict_form(parameters: dict[str, Any]) -> None:
    assert strict_parameters(parameters) is None


def test_strict_null_means_not_given_only_for_optional_arguments() -> None:
    raw = body()
    call = raw["choices"][0]["message"]["tool_calls"][0]["function"]
    call["name"] = "read_file"
    call["arguments"] = '{"rationale": null, "path": "a.py", "start_line": null, "end_line": 4}'

    def complete(cfg: ModelConfig) -> dict[str, Any] | None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=raw)))
        resp = asyncio.run(OpenAICompatibleProvider(cfg, KEY, client=client).complete(agent_request(cfg)))
        return resp.tool_calls[0].arguments

    assert complete(STRICT) == {"rationale": None, "path": "a.py", "end_line": 4}  # still refused by the runtime
    assert complete(CFG) == {"rationale": None, "path": "a.py", "start_line": None, "end_line": 4}


def test_strict_tools_changes_the_hash_only_when_on() -> None:
    root = Path(__file__).parents[3] / "configs" / "models"

    def load(name: str) -> ModelConfig:
        return ModelConfig.model_validate(yaml.safe_load((root / name).read_text(encoding="utf-8")))

    old, strict = load("openai-gpt-6-luna-coder.yaml"), load("openai-gpt-6-luna-coder-strict.yaml")
    # recorded runs and configs/experiments/pilot refer to this hash
    assert old.content_hash() == "sha256:c4aa19e22acd9de41f3317eb2d29efa6673e42b9c5e2d3f782bfcaaa55e8026a"
    assert strict.content_hash() != old.content_hash()
    assert strict.model_copy(update={"strict_tools": False}) == old
    assert ModelConfig.model_validate_json(strict.canonical_json()) == strict
