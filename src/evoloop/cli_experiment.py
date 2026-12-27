"""``evoloop experiment run``: baselines B0-B2 on a pilot split (M4, ADR-023).

    evoloop experiment run --config configs/experiments/pilot/b0.yaml --config .../b1.yaml --config .../b2.yaml \
        --split benchmarks/evobench-pilot/splits/m4-pilot.yaml [--dry-run]

Before anything runs: the configs must resolve against ``configs/`` and the benchmark manifest, be fair to each
other, and name the same benchmark as the split; every sealed bundle is checked against the lock. ``--dry-run``
stops there and prints the run count and the worst-case cost.

A real run connects to Postgres twice (learner role for core data, evaluation role for the sealed test runs) and to
Qdrant, runs everything in the Docker sandbox, and writes ``<out>/<run tag>/results.json`` (configs, split, learning
settings, environment, results). Real-provider spending is capped by the ledger (``EVOLOOP_BUDGET_USD``); every model
call, the skill extractor's included, is recorded in it. API keys come only from the environment (``.env``).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

from evoloop.cli_db import DbCliError, artifact_root, engine_for
from evoloop.contracts.benchmark import BenchmarkManifest
from evoloop.contracts.enums import Workload
from evoloop.contracts.experiment import ExperimentConfig
from evoloop.contracts.model import ModelConfig
from evoloop.contracts.protocols import ModelProvider
from evoloop.contracts.task import TaskSpec
from evoloop.evaluation.sealed.pilot import PilotGrader, sealed_trajectory_store
from evoloop.experiments.baselines import (
    BaselineRunner,
    ExperimentError,
    LearningSettings,
    PilotSplit,
    Services,
    check_configs,
    results_document,
)
from evoloop.experiments.catalog import ConfigCatalog, load_yaml_contract
from evoloop.memory.embedding import HashingEmbedder
from evoloop.memory.store import MemoryStore
from evoloop.memory.vector import QdrantIndex, QdrantSettings, VectorConfigError
from evoloop.runtime.providers.openai_compat import OpenAICompatibleProvider
from evoloop.runtime.redaction import Redactor
from evoloop.runtime.repos import LocalRepoResolver
from evoloop.runtime.sandbox.docker import DockerSandboxFactory
from evoloop.runtime.spend import MeteredProvider, SpendLedger
from evoloop.trajectory.artifacts import LocalArtifactStore


def planned_runs(cfg: ExperimentConfig, split: PilotSplit, settings: LearningSettings) -> int:
    """Upper bound on the agent runs of one configuration."""
    runs = len(cfg.schedule.test_checkpoints) * len(split.test)
    if cfg.learning.memory:
        runs += min(
            cfg.budget.train_exposures, cfg.schedule.generations * min(cfg.schedule.train_batch, len(split.train))
        )
    if cfg.learning.consolidation:
        pairs = min(settings.trial_rule.min_pairs, len(split.trial))
        runs += cfg.schedule.generations * settings.skills_per_generation * 2 * pairs
    return runs


def _git() -> dict[str, Any]:
    def out(*argv: str) -> str:
        try:
            done = subprocess.run(["git", *argv], capture_output=True, text=True, check=False, timeout=30)  # noqa: S603, S607 - fixed argv
        except (OSError, subprocess.TimeoutExpired):
            return ""
        return done.stdout.strip() if done.returncode == 0 else ""

    return {"commit": out("rev-parse", "HEAD") or None, "dirty": bool(out("status", "--porcelain"))}


def _provider(config: ModelConfig, key_env: str | None) -> tuple[ModelProvider, tuple[str, ...]]:
    if config.provider != "openai_compatible":
        raise ExperimentError(
            f"{config.workload.value}: a real experiment run needs an openai_compatible model config (fake models are "
            "for tests; use --dry-run to check fake configs)"
        )
    env = key_env or ("OPENAI_API_KEY" if urlsplit(config.base_url).hostname == "api.openai.com" else None)
    key = None
    if env:
        key = os.environ.get(env)
        if not key:
            raise ExperimentError(f"environment variable {env} is not set (put it in .env)")
    return OpenAICompatibleProvider(config, key), (key,) if key else ()


def _ledger(args: argparse.Namespace) -> SpendLedger:
    raw = args.budget_usd if args.budget_usd is not None else os.environ.get("EVOLOOP_BUDGET_USD")
    if raw is None:
        raise ExperimentError("real-provider runs need a budget: set EVOLOOP_BUDGET_USD in .env or pass --budget-usd")
    try:
        return SpendLedger(Path(args.ledger), float(raw))
    except ValueError:
        raise ExperimentError(f"budget is not a number: {raw!r}") from None


def _tasks(path: Path) -> dict[str, TaskSpec]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {t["task_id"]: TaskSpec.model_validate(t) for t in data.get("tasks", [])}


async def experiment_command(args: argparse.Namespace) -> dict[str, object]:
    public, sealed = Path(args.public), Path(args.sealed)
    manifest = load_yaml_contract(public / "manifest.yaml", BenchmarkManifest)
    catalog = ConfigCatalog.load(Path(args.configs), [public / "manifest.yaml"])
    cfgs = [load_yaml_contract(Path(p), ExperimentConfig) for p in args.config]
    problems = [f"{c.name}: {p}" for c in cfgs for p in catalog.unresolved(c)]
    if problems:
        raise ExperimentError("unresolved references:\n  " + "\n  ".join(problems))
    split = PilotSplit.load(Path(args.split), manifest)
    settings = LearningSettings()
    cfg = cfgs[0]
    v0 = catalog.harness[cfg.initial_agent_version]
    coder_cfg = catalog.models[cfg.models[Workload.CODER]]
    extractor_cfg = catalog.models[cfg.models[Workload.SKILL_EXTRACTOR]]
    repos = LocalRepoResolver.from_variants(public / "repos")
    factory = DockerSandboxFactory(cfg.sandbox)
    grader = PilotGrader(factory, repos, sealed, public / "sealed.lock.json")
    grader.check([*split.train, *split.trial, *split.test])
    tasks = _tasks(public / "tasks.yaml")
    runs = {c.name: planned_runs(c, split, settings) for c in cfgs}
    plan = {
        "configs": [c.name for c in cfgs],
        "split": {"train": len(split.train), "trial": len(split.trial), "test": len(split.test)},
        "planned_runs": runs,
        "worst_case_usd": round(sum(runs.values()) * cfg.limits.max_usd, 4),
        "coder_model": coder_cfg.model_id,
        "skill_extractor_model": extractor_cfg.model_id,
    }
    check_configs(cfgs, v0, split, catalog.models.values(), coder_cfg, extractor_cfg)
    if args.dry_run:
        return {"dry_run": True, **plan}

    ledger = _ledger(args)
    coder, coder_secret = _provider(coder_cfg, args.api_key_env)
    extractor, extractor_secret = _provider(extractor_cfg, args.api_key_env)
    try:
        qdrant = QdrantSettings.from_env()
    except VectorConfigError as exc:
        raise DbCliError(str(exc)) from exc
    run_tag = args.run_tag or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    learner, evaluator = engine_for("learner"), engine_for("eval")
    client = qdrant.client()
    embedder = HashingEmbedder()
    started = datetime.now(UTC)
    try:
        index = QdrantIndex(client, embedder.embedder_id, embedder.dim, qdrant.prefix)
        services = Services(
            coder=MeteredProvider(coder, coder_cfg, ledger, "experiment-coder"),
            coder_config=coder_cfg,
            extractor=MeteredProvider(extractor, extractor_cfg, ledger, "experiment-skill-extractor"),
            extractor_config=extractor_cfg,
            sandboxes=factory,
            repos=repos,
            learner=learner,
            memory=MemoryStore(learner, index, embedder),
            sealed_runs=sealed_trajectory_store(evaluator),
            grader=grader,
            blobs=LocalArtifactStore(artifact_root()),
            redactor=Redactor.from_environment(extra=coder_secret + extractor_secret),
            ledger=ledger,
        )
        runner = BaselineRunner(
            services,
            v0,
            tasks,
            split,
            list(catalog.models.values()),
            settings,
            progress=lambda line: print(line, file=sys.stderr, flush=True),
        )
        spent_before = ledger.spent()
        results = await runner.run(cfgs, run_tag)
    finally:
        await client.close()
        await learner.dispose()
        await evaluator.dispose()
    environment = {
        "run_tag": run_tag,
        "started_at": started.isoformat(),
        "ended_at": datetime.now(UTC).isoformat(),
        "git": _git(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "sandbox": cfg.sandbox.model_dump(mode="json"),
        "benchmark": cfg.benchmark.model_dump(mode="json"),
        "initial_agent_version": cfg.initial_agent_version,
        "models": {w.value: h for w, h in sorted(cfg.models.items())},
        "embedder": embedder.embedder_id,
        "spent_usd": round(ledger.spent() - spent_before, 6),
    }
    doc = results_document(results, split, settings, environment)
    out = Path(args.out) / run_tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return {
        "results": str(out / "results.json"),
        "spent_usd": environment["spent_usd"],
        "budget_remaining_usd": round(ledger.remaining(), 6),
        "pass_rates": {c["name"]: [cp["pass_rate"] for cp in c["checkpoints"]] for c in doc["configs"]},
        "skills": {c["name"]: [(s["name"], s["decision"]) for s in c["skills"]] for c in doc["configs"]},
    }


def add_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    ex = sub.add_parser("experiment", help="run experiments (M4: baselines B0-B2 on a pilot split)")
    exs = ex.add_subparsers(dest="experiment_command", required=True)
    run = exs.add_parser("run", help="run fair B0/B1/B2 configurations on a pilot split")
    run.add_argument("--config", action="append", required=True, help="ExperimentConfig YAML (repeat per baseline)")
    run.add_argument("--split", default="benchmarks/evobench-pilot/splits/m4-pilot.yaml")
    run.add_argument("--public", default="benchmarks/evobench-pilot")
    run.add_argument("--sealed", default="benchmarks/sealed/evobench-pilot/build")
    run.add_argument("--configs", default="configs", help="config root (harness/ and models/)")
    run.add_argument("--out", default="var/experiments")
    run.add_argument("--run-tag", help="suffix of every experiment id (default: UTC timestamp)")
    run.add_argument("--api-key-env", help="env var holding the API key (default OPENAI_API_KEY for api.openai.com)")
    run.add_argument("--dry-run", action="store_true", help="check everything and print the plan; run nothing")
    run.add_argument("--budget-usd", help="total real-provider budget (default: EVOLOOP_BUDGET_USD from .env)")
    run.add_argument("--ledger", default="var/spend/ledger.jsonl", help="append-only spend ledger")
