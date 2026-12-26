"""M0-T13: FakeProvider is deterministic and interchangeable behind ModelProvider."""

from __future__ import annotations

import asyncio

import pytest

from evoloop.contracts.enums import Workload
from evoloop.contracts.model import ChatMessage, ChatRequest, ModelConfig, Pricing, ToolCallRequest
from evoloop.contracts.protocols import ModelProvider
from evoloop.runtime.providers.fake import (
    FakeProvider,
    FakeRule,
    FakeScript,
    FakeScriptExhaustedError,
    NoMatchingRuleError,
    ProviderConfigError,
    count_tokens,
)
from evoloop.runtime.providers.pricing import compute_cost_usd
from tests.factories import coder_model

SCRIPT = FakeScript(
    mode="match",
    rules=(
        FakeRule(
            when_contains="failing test",
            tool_calls=(ToolCallRequest(call_id="c1", name="run_tests", arguments={"path": "tests"}),),
            finish_reason="tool_calls",
        ),
        FakeRule(content="Done."),
    ),
)


def request(cfg: ModelConfig, text: str) -> ChatRequest:
    return ChatRequest(
        workload=Workload.CODER,
        model_config_hash=cfg.content_hash(),
        messages=(ChatMessage(role="system", content="sys"), ChatMessage(role="user", content=text)),
    )


def run(provider: FakeProvider, req: ChatRequest):  # type: ignore[no-untyped-def]
    return asyncio.run(provider.complete(req))


def test_same_script_and_request_give_same_response() -> None:
    cfg = coder_model()
    req = request(cfg, "there is a failing test")
    a, b = run(FakeProvider(SCRIPT, cfg), req), run(FakeProvider(SCRIPT, cfg), req)
    assert a == b
    p = FakeProvider(SCRIPT, cfg)
    assert run(p, req) == run(p, req)  # match mode is stateless
    assert a.tool_calls[0].name == "run_tests"
    assert run(p, request(cfg, "anything else")).message.content == "Done."


def test_sequential_mode_and_exhaustion() -> None:
    cfg = coder_model()
    p = FakeProvider(FakeScript(rules=(FakeRule(content="one"), FakeRule(content="two"))), cfg)
    req = request(cfg, "x")
    assert [run(p, req).message.content for _ in range(2)] == ["one", "two"]
    with pytest.raises(FakeScriptExhaustedError):
        run(p, req)


def test_no_matching_rule() -> None:
    cfg = coder_model()
    p = FakeProvider(FakeScript(mode="match", rules=(FakeRule(when_contains="zzz"),)), cfg)
    with pytest.raises(NoMatchingRuleError):
        run(p, request(cfg, "x"))


def test_routing_mismatch_rejected() -> None:
    cfg = coder_model()
    other = cfg.model_copy(update={"model_id": "other"})
    with pytest.raises(ProviderConfigError, match="different model config"):
        run(FakeProvider(SCRIPT, cfg), request(other, "x"))


def test_requires_fake_provider_config() -> None:
    real = coder_model().model_copy(update={"provider": "openai_compatible"})
    with pytest.raises(ProviderConfigError):
        FakeProvider(SCRIPT, real)


def test_satisfies_protocol() -> None:
    assert isinstance(FakeProvider(SCRIPT, coder_model()), ModelProvider)


def test_usage_and_cost_are_deterministic() -> None:
    assert count_tokens("abcdefgh") == 2
    assert count_tokens("abcdefghi") == 3
    priced = ModelConfig.model_validate(
        {
            **coder_model().model_dump(mode="json"),
            "pricing": Pricing(version="test", usd_per_mtok_prompt=1.0, usd_per_mtok_completion=2.0).model_dump(
                mode="json"
            ),
        }
    )
    resp = run(FakeProvider(FakeScript(rules=(FakeRule(content="x" * 400),)), priced), request(priced, "y" * 397))
    # prompt = "sys" + 397 chars = 400 bytes -> 100 tokens; completion 400 bytes -> 100 tokens
    assert (resp.usage.prompt_tokens, resp.usage.completion_tokens) == (100, 100)
    assert resp.cost_usd == pytest.approx((100 * 1.0 + 100 * 2.0) / 1e6)
    assert resp.cost_usd == compute_cost_usd(resp.usage, priced.pricing)
