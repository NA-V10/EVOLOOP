"""Spend ledger, .env loading and check-provider (mock HTTP: no key, no network, no cost)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import pytest

from evoloop import cli
from evoloop.runtime.spend import BudgetExhaustedError, SpendLedger
from tests.factories import CONFIGS

LUNA = str(CONFIGS / "models" / "openai-gpt-6-luna-coder.yaml")


def test_ledger_caps_total_spend(tmp_path: Path) -> None:
    ledger = SpendLedger(tmp_path / "l.jsonl", budget_usd=0.10)
    ledger.ensure_room(0.06)
    ledger.record(kind="run", ref="a", model_id="m", cost_usd=0.06, prompt_tokens=1, completion_tokens=1)
    assert ledger.spent() == pytest.approx(0.06) and ledger.remaining() == pytest.approx(0.04)
    ledger.ensure_room(0.04)
    with pytest.raises(BudgetExhaustedError, match="exceed"):
        ledger.ensure_room(0.05)
    assert SpendLedger(tmp_path / "l.jsonl", budget_usd=0.10).spent() == pytest.approx(0.06)  # persisted


def test_env_file_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("EVO_T_A", "EVO_T_B", "EVO_T_C", "EVO_T_EMPTY", "EVO_T_KEEP"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("EVO_T_KEEP", "from-shell")
    env = tmp_path / ".env"
    env.write_text(
        "# comment\nEVO_T_A=plain  # inline\nexport EVO_T_B='quoted # not a comment'\nEVO_T_C=\"x\"\n"
        "EVO_T_EMPTY=\nEVO_T_KEEP=from-file\nnot a pair\n",
        encoding="utf-8",
    )
    names = cli.load_env_file(env)
    assert os.environ["EVO_T_A"] == "plain"
    assert os.environ["EVO_T_B"] == "quoted # not a comment"
    assert os.environ["EVO_T_C"] == "x"
    assert "EVO_T_EMPTY" not in os.environ
    assert os.environ["EVO_T_KEEP"] == "from-shell"
    assert sorted(names) == ["EVO_T_A", "EVO_T_B", "EVO_T_C"]
    assert cli.load_env_file(tmp_path / "missing") == []


def _mock_openai(monkeypatch: pytest.MonkeyPatch, seen: list[httpx.Request]) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(
            200,
            json={
                "model": "gpt-6-luna-2026-09-22",
                "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
                    "tool_calls": [{"id": "call_1", "type": "function",
                                    "function": {"name": "ping", "arguments": '{"message": "ok"}'}}]}}],
                "usage": {"prompt_tokens": 60, "completion_tokens": 10},
            },
        )  # fmt: skip

    real_client = httpx.AsyncClient

    def client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        return real_client(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(httpx, "AsyncClient", client)


def test_check_provider_records_spend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[httpx.Request] = []
    _mock_openai(monkeypatch, seen)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key-0000")
    ledger = tmp_path / "ledger.jsonl"
    code = cli.main(["check-provider", "--model", LUNA, "--budget-usd", "0.5", "--ledger", str(ledger)])
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["model_id_reported"] == "gpt-6-luna-2026-09-22"
    assert out["cost_usd"] == pytest.approx((60 * 0.10 + 10 * 0.50) / 1e6)
    body = json.loads(seen[0].content)
    assert body["model"] == "gpt-6-luna" and "max_completion_tokens" in body
    assert seen[0].headers["authorization"] == "Bearer sk-test-not-a-real-key-0000"
    (entry,) = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert entry["kind"] == "check-provider" and entry["cost_usd"] == pytest.approx(out["cost_usd"])
    assert "sk-test" not in ledger.read_text()


def test_real_runs_refused_without_budget_or_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key-0000")
    monkeypatch.delenv("EVOLOOP_BUDGET_USD", raising=False)
    monkeypatch.setenv("EVOLOOP_ENV_FILE", str(tmp_path / "none.env"))
    assert cli.main(["check-provider", "--model", LUNA, "--ledger", str(tmp_path / "l.jsonl")]) == 2
    assert "need a budget" in capsys.readouterr().err
    # A run whose worst case does not fit the remaining budget is refused before any request is sent.
    seen: list[httpx.Request] = []
    _mock_openai(monkeypatch, seen)
    args = ["run-task", "--task", "toy-ranges", "--model", LUNA, "--budget-usd", "0.05", "--max-usd", "0.05",
            "--ledger", str(tmp_path / "l.jsonl"), "--out", str(tmp_path / "runs")]  # fmt: skip
    assert cli.main(args) == 2
    assert "refusing" in capsys.readouterr().err and not seen


def test_official_endpoint_defaults_to_openai_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """run-task without --api-key-env must still authenticate against api.openai.com (pilot run 1 sent none)."""
    import argparse

    from evoloop.contracts.model import ModelConfig
    from evoloop.experiments.catalog import load_yaml_contract

    config = load_yaml_contract(Path(LUNA), ModelConfig)
    args = argparse.Namespace(api_key_env=None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(cli.CliError, match="OPENAI_API_KEY is not set"):
        cli._provider(args, config)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key-0000")
    _, secrets = cli._provider(args, config)
    assert secrets == ("sk-test-not-a-real-key-0000",)
    local = config.model_copy(update={"base_url": "http://localhost:8000/v1"})
    assert cli._provider(args, local)[1] == ()
