"""M4 pieces that need no database: learning overlays, the pilot split, run planning and the metered provider."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from evoloop.cli_experiment import planned_runs
from evoloop.contracts.benchmark import BenchmarkManifest
from evoloop.contracts.experiment import ExperimentConfig
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.model import ChatMessage, ChatRequest
from evoloop.experiments.catalog import ConfigCatalog, load_yaml_contract
from evoloop.experiments.fairness import check_fairness
from evoloop.experiments.overlay import learning_harness
from evoloop.experiments.setup import ExperimentError, LearningSettings, PilotSplit
from evoloop.runtime.providers.fake import FakeProvider, FakeScript
from evoloop.runtime.spend import BudgetExhaustedError, MeteredProvider, SpendLedger, worst_case_usd
from tests import factories
from tests.fakes import text_reply

PILOT = factories.ROOT / "benchmarks" / "evobench-pilot"
PILOT_CONFIGS = [factories.CONFIGS / "experiments" / "pilot" / f"b{i}.yaml" for i in range(3)]


def manifest() -> BenchmarkManifest:
    return load_yaml_contract(PILOT / "manifest.yaml", BenchmarkManifest)


def pilot_configs() -> list[ExperimentConfig]:
    return [load_yaml_contract(p, ExperimentConfig) for p in PILOT_CONFIGS]


def test_overlays_differ_from_v0_only_where_the_learning_flags_say() -> None:
    v0 = factories.v0_bundle()
    b0, b1, b2 = (c.learning for c in pilot_configs())
    assert learning_harness(v0, b0) == v0
    h1 = learning_harness(v0, b1)
    h2 = learning_harness(v0, b2, "skills-1")
    for h in (h1, h2):
        assert h.instructions == v0.instructions and h.planning == v0.planning
        assert h.tools.permissions == v0.tools.permissions
        names = [p.name for p in h.workflow.phases]
        assert names[0] == "retrieve" and names[-2:] == ["reflect", "finish"]
        assert h.workflow.reflect_on_failure and h.workflow.max_reflections == 1 and h.retrieval.episodic.enabled
    assert not h1.retrieval.semantic.enabled and "invoke_skill" not in h1.tools.enabled
    assert h2.retrieval.semantic.enabled and "invoke_skill" in h2.tools.enabled and h2.skills.snapshot_id == "skills-1"
    assert learning_harness(v0, b2) != h2 and "invoke_skill" not in learning_harness(v0, b2).tools.enabled
    with pytest.raises(ValueError, match="consolidation"):
        learning_harness(v0, b1, "skills-1")


def test_pilot_configs_resolve_and_are_fair() -> None:
    cfgs = pilot_configs()
    check_fairness(cfgs)
    catalog = ConfigCatalog.load(factories.CONFIGS, [PILOT / "manifest.yaml"])
    assert all(not catalog.unresolved(c) for c in cfgs)
    assert [c.baseline.value for c in cfgs] == ["B0", "B1", "B2"]
    pilot_agent = load_yaml_contract(factories.CONFIGS / "harness/v0-pilot.yaml", HarnessBundle)
    assert cfgs[0].initial_agent_version == pilot_agent.content_hash()


def test_the_pilot_split_is_repository_disjoint_and_reserves_trial_tasks() -> None:
    split = PilotSplit.load(PILOT / "splits" / "m4-pilot.yaml", manifest())
    repo = {t.task_id: t.repository.name for t in manifest().tasks}
    assert {repo[t] for t in split.test} == {"kvstore"}
    assert {repo[t] for t in (*split.train, *split.trial)} == {"ledger", "minicron"}
    assert not set(split.trial) & set(split.train) and len(split.train) == 6 and len(split.test) == 4
    assert split.digest() == PilotSplit.load(PILOT / "splits" / "m4-pilot.yaml", manifest()).digest()
    runs = [sum(planned_runs(c, split, LearningSettings()).values()) for c in pilot_configs()]
    assert runs == [4, 8 + 6, 8 + 6 + 4]  # B0's agent never changes: its second checkpoint is reused


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            "manifest_hash: 'sha256:" + "0" * 64 + "'\ntrain_repositories: [ledger]\ntest_repositories: [kvstore]\n",
            "manifest",
        ),
        ("train_repositories: [ledger]\ntest_repositories: [ledger]\n", "overlap"),
        ("train_repositories: [ledger]\ntest_repositories: [nowhere]\n", "not in the benchmark"),
        ("train_repositories: [ledger]\ntest_repositories: [kvstore]\ntrial_tasks: [kvstore-ttl-boundary]\n", "trial"),
    ],
)
def test_bad_splits_are_refused(tmp_path: Path, body: str, message: str) -> None:
    if "manifest_hash" not in body:
        body = f"manifest_hash: '{manifest().content_hash()}'\n" + body
    path = tmp_path / "split.yaml"
    path.write_text("name: bad\n" + body, encoding="utf-8")
    with pytest.raises(ExperimentError, match=message):
        PilotSplit.load(path, manifest())


def test_the_metered_provider_checks_and_records_every_call(tmp_path: Path) -> None:
    config = factories.coder_model()
    request = ChatRequest(
        workload=config.workload,
        model_config_hash=config.content_hash(),
        messages=(ChatMessage(role="user", content="hi"),),
    )
    ledger = SpendLedger(tmp_path / "ledger.jsonl", 1.0)
    inner = FakeProvider(FakeScript(rules=(text_reply("a"), text_reply("b"))), config)
    metered = MeteredProvider(inner, config, ledger, "coder")
    asyncio.run(metered.complete(request))
    assert len(ledger.path.read_text(encoding="utf-8").splitlines()) == 1
    priced = config.model_copy(update={"pricing": config.pricing.model_copy(update={"usd_per_mtok_completion": 1e6})})
    assert worst_case_usd(priced, request) == pytest.approx(config.max_output_tokens)
    broke = MeteredProvider(inner, priced, SpendLedger(tmp_path / "other.jsonl", 1.0), "coder")
    with pytest.raises(BudgetExhaustedError):
        asyncio.run(broke.complete(request))
    assert len(inner.calls) == 1  # refused before the provider was called
