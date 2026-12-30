"""Command-line entry point.

* ``evoloop run-task`` runs one task once in the Docker sandbox and writes a trajectory. With ``--sealed`` it also
  grades the final patch against the task's sealed bundle (pilot grader).
* ``evoloop candidates ...`` and ``evoloop lineage`` drive the evolution engine (M5; see ``evoloop.cli_evolution``).
* ``evoloop pointer``, ``evoloop promotions`` and ``evoloop rollback`` read and move active versions through the
  promotion gate's records (M6; see ``evoloop.cli_promotion``).
* ``evoloop policy ...`` inspects and rolls back the REPO meta-policy (M7; see ``evoloop.cli_policy``).
* ``evoloop experiment ...`` plans, runs, exports and reports studies of B0-B4 (M8; see ``evoloop.cli_experiment``).
* ``evoloop bench-build`` builds a benchmark (public specs and base trees, sealed bundles and lock) from its sealed
  source; ``evoloop bench-validate`` checks every task in the sandbox (research-methodology section 4).

``run-task`` details:

It is the M1 tool for the budget pilot (measured tokens and cost per run with a real provider) and for smoke tests.
It does not evaluate or learn anything. A run's visible-test result is reported only as what the agent saw; the
optional ``--hidden-check`` is a toy-task convenience for runtime testing, not a sealed evaluation (benchmark checks
live in the sealed store and are run only by the evaluation engine; ``--sealed`` uses that store's pilot grader).

API keys are read from the environment variable named by ``--api-key-env``, never from arguments or files, and the
key is registered with the redactor so it cannot appear in the trajectory.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from evoloop.benchmark.identity import BenchmarkIdentityError, check_identity
from evoloop.cli_api import add_parsers as add_api_parsers
from evoloop.cli_api import api_command
from evoloop.cli_db import DbCliError, add_db_role_arg, artifact_root, db_command, engine_for, trajectories_command
from evoloop.cli_db import add_parsers as add_db_parsers
from evoloop.cli_evolution import add_parsers as add_evolution_parsers
from evoloop.cli_evolution import candidates_command, lineage_command
from evoloop.cli_experiment import add_parsers as add_experiment_parsers
from evoloop.cli_experiment import experiment_command
from evoloop.cli_memory import add_parsers as add_memory_parsers
from evoloop.cli_memory import analyze_command, experiences_command, memory_command
from evoloop.cli_policy import add_parsers as add_policy_parsers
from evoloop.cli_policy import policy_command
from evoloop.cli_promotion import add_parsers as add_promotion_parsers
from evoloop.cli_promotion import promotion_command
from evoloop.contracts.benchmark import BenchmarkManifest
from evoloop.contracts.enums import RunPurpose, Workload
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.model import ChatMessage, ChatRequest, ModelConfig, ToolSchema
from evoloop.contracts.protocols import EventSink, ModelProvider
from evoloop.contracts.sandbox import SandboxSpec
from evoloop.contracts.task import ExecutionLimits, TaskSpec
from evoloop.contracts.trajectory import RunResult, Trajectory
from evoloop.evaluation.sealed.authoring import AuthoringError, build
from evoloop.evaluation.sealed.grading import SealedBundle, SealedIntegrityError, grade_patch, load_lock
from evoloop.evaluation.sealed.validation import validate_task
from evoloop.experiments.catalog import load_yaml_contract
from evoloop.experiments.fairness import FairnessViolationError
from evoloop.experiments.setup import ExperimentError
from evoloop.registry.store import PostgresRegistry, RegistryError
from evoloop.runtime.loop import AgentLoop
from evoloop.runtime.memory_view import EmptyMemoryView
from evoloop.runtime.providers.errors import ProviderError
from evoloop.runtime.providers.fake import FakeProvider, FakeScript
from evoloop.runtime.providers.openai_compat import OpenAICompatibleProvider
from evoloop.runtime.providers.replay import RecordingProvider, ReplayProvider
from evoloop.runtime.redaction import Redactor
from evoloop.runtime.repos import LocalRepoResolver, RepositoryError
from evoloop.runtime.sandbox.base import HARNESS_GIT
from evoloop.runtime.sandbox.docker import DockerSandboxFactory
from evoloop.runtime.spend import BudgetExhaustedError, SpendLedger
from evoloop.trajectory.artifacts import InMemoryArtifactStore, LocalArtifactStore
from evoloop.trajectory.replay import compare_replay
from evoloop.trajectory.sinks import CollectingSink, TrajectoryHeader, assemble_trajectory
from evoloop.trajectory.store import PostgresEventSink, TrackingArtifactStore, TrajectoryNotFoundError, TrajectoryStore


class CliError(Exception):
    pass


def _load_task(tasks_file: Path, task_id: str) -> TaskSpec:
    data = yaml.safe_load(tasks_file.read_text(encoding="utf-8"))
    for raw in data.get("tasks", []):
        if raw.get("task_id") == task_id:
            return TaskSpec.model_validate(raw)
    raise CliError(f"task {task_id!r} not found in {tasks_file}")


def _provider(args: argparse.Namespace, config: ModelConfig) -> tuple[ModelProvider, tuple[str, ...]]:
    secrets: tuple[str, ...] = ()
    inner: ModelProvider
    if getattr(args, "replay", None):
        inner = ReplayProvider(Path(args.replay), mode="sequential")
    elif config.provider == "fake":
        if not getattr(args, "fake_script", None):
            raise CliError("a provider='fake' model config needs --fake-script")
        inner = FakeProvider(load_yaml_contract(Path(args.fake_script), FakeScript), config)
    elif config.provider == "openai_compatible":
        key = None
        key_env = args.api_key_env
        if key_env is None and urlsplit(config.base_url).hostname == "api.openai.com":
            key_env = "OPENAI_API_KEY"  # the official endpoint always needs one; local endpoints may not
        if key_env:
            key = os.environ.get(key_env)
            if not key:
                raise CliError(f"environment variable {key_env} is not set (put it in .env)")
            secrets = (key,)
        inner = OpenAICompatibleProvider(config, key)
    else:
        raise CliError(f"unsupported provider {config.provider!r}")
    if getattr(args, "record", None):
        inner = RecordingProvider(inner, Path(args.record))
    return inner, secrets


async def _hidden_check(factory: DockerSandboxFactory, repo_tar: bytes, patch: str, check: Path) -> bool:
    sb = await factory.create(repo_tar, "hidden-check")
    try:
        if patch:
            applied = await sb.exec((*HARNESS_GIT, "apply", "--index", "-"), timeout_s=60, stdin=patch.encode())
            if applied.exit_code != 0:
                return False
        await sb.write_text("hidden_check.py", check.read_text(encoding="utf-8"))
        res = await sb.exec(
            ("python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "hidden_check.py"), timeout_s=300
        )
        return res.exit_code == 0
    finally:
        await sb.close()


RUN_OVERSHOOT_USD = 0.01
"""Slack over --max-usd for the ledger check: the per-run guard stops a run after the call that crosses its limit."""


def load_env_file(path: Path) -> list[str]:
    """Set KEY=VALUE pairs from ``path`` into the environment (existing variables win). Returns the names set.

    Values are never printed or logged. Empty values are skipped, so a placeholder line does nothing.
    """
    if not path.is_file():
        return []
    names: list[str] = []
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        key, value = key.strip(), value.strip()
        if value[:1] in ("'", '"') and value[-1:] == value[:1] and len(value) >= 2:
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].strip()  # unquoted: drop an inline comment
        if key and value and key not in os.environ:
            os.environ[key] = value
            names.append(key)
    return names


def _ledger(args: argparse.Namespace, config: ModelConfig) -> SpendLedger | None:
    """The spend ledger for runs that cost real money (a real provider, not a replay)."""
    if config.provider != "openai_compatible" or getattr(args, "replay", None):
        return None
    raw = args.budget_usd if args.budget_usd is not None else os.environ.get("EVOLOOP_BUDGET_USD")
    if raw is None:
        raise CliError("real-provider runs need a budget: set EVOLOOP_BUDGET_USD in .env or pass --budget-usd")
    try:
        budget = float(raw)
    except ValueError:
        raise CliError(f"budget is not a number: {raw!r}") from None
    return SpendLedger(Path(args.ledger), budget)


async def run_task(args: argparse.Namespace) -> dict[str, object]:
    task = _load_task(Path(args.tasks), args.task)
    config = load_yaml_contract(Path(args.model), ModelConfig)
    if config.workload is not Workload.CODER:
        raise CliError("--model must be a coder model config")
    bundle = load_yaml_contract(Path(args.harness), HarnessBundle)
    limits = ExecutionLimits(
        max_steps=args.max_steps,
        max_tokens=args.max_tokens,
        wall_seconds=args.wall_seconds,
        max_usd=args.max_usd,
        command_timeout_seconds=args.command_timeout,
    )
    resolver = _resolver(Path(args.repos), args.repos_layout)
    sealed_bundle: SealedBundle | None = None
    if args.sealed:  # verify the bundle against the lock before spending anything on a run
        lock = load_lock(Path(args.lock) if args.lock else Path(args.tasks).parent / "sealed.lock.json")
        sealed_bundle = SealedBundle.load(Path(args.sealed), task.task_id, lock)
    provider, secrets = _provider(args, config)  # key check first; no request is sent until the loop runs
    ledger = _ledger(args, config)
    if ledger is not None:
        ledger.ensure_room(args.max_usd + RUN_OVERSHOOT_USD)
    out = Path(args.out)
    header = TrajectoryHeader(
        task_id=task.task_id,
        agent_version_hash=bundle.content_hash(),
        model_config_hashes={Workload.CODER: config.content_hash()},
        purpose=RunPurpose.PILOT,
        seed=args.seed,
        repository=task.repository,
        limits=limits,
    )
    redactor = Redactor.from_environment(extra=secrets)
    factory = DockerSandboxFactory(SandboxSpec())
    if not args.db:
        store: LocalArtifactStore | TrackingArtifactStore = LocalArtifactStore(out / "artifacts")
        sink: EventSink = CollectingSink()
        traj, result = await _run(args, provider, config, factory, resolver, store, redactor, task, bundle, limits,
                                  header, sink)  # fmt: skip
    else:
        engine = engine_for(args.db_role)
        try:
            registry = PostgresRegistry(engine)
            await registry.register(bundle, origin="manual")
            await registry.register_model_config(config)
            tracking = TrackingArtifactStore(LocalArtifactStore(artifact_root()))
            db_store = TrajectoryStore(engine)
            recording = out / "recordings" / f"{os.getpid()}-{datetime.now(UTC):%Y%m%dT%H%M%S%f}.jsonl"
            recorded = provider if args.replay else RecordingProvider(provider, recording)
            stream = db_store.sink(header, tracking)
            store = tracking
            traj, result = await _run(args, recorded, config, factory, resolver, tracking, redactor, task, bundle,
                                      limits, header, stream)  # fmt: skip
            if recording.exists():  # recorded responses, redacted like every other artifact
                ref = tracking.put(redactor.redact_bytes(recording.read_bytes()), "application/x-ndjson")
                traj = traj.model_copy(update={"recording_ref": ref})
                recording.unlink()
            await db_store.finalize(traj, tracking.records.values())
        finally:
            await engine.dispose()
    if ledger is not None:
        ledger.record(
            kind="run-task",
            ref=result.trajectory_id,
            model_id=config.model_id,
            cost_usd=result.cost_usd,
            prompt_tokens=result.usage.prompt_tokens,
            completion_tokens=result.usage.completion_tokens,
        )
    traj_dir = out / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    traj_path = traj_dir / f"{traj.trajectory_id}.json"
    traj_path.write_text(traj.model_dump_json(indent=2), encoding="utf-8")
    summary: dict[str, object] = {
        "trajectory": str(traj_path),
        "task_id": task.task_id,
        "outcome": result.outcome.value,
        "visible_tests_passed": traj.visible_tests.all_passed if traj.visible_tests else None,
        "steps": sum(1 for e in traj.events if e.type == "tool_invoked"),
        "prompt_tokens": result.usage.prompt_tokens,
        "completion_tokens": result.usage.completion_tokens,
        "cached_tokens": result.usage.cached_tokens,
        "cost_usd": result.cost_usd,
        "wall_s": round(result.wall_ms / 1000, 2),
        "model_id": config.model_id,
    }
    if args.db:
        summary["stored"] = {"trajectory_id": traj.trajectory_id, "recording_ref": traj.recording_ref}
    patch = store.get(result.final_patch_ref).decode("utf-8") if result.final_patch_ref else ""
    if args.hidden_check:
        tar = resolver.tar(task.repository)
        summary["hidden_check_passed"] = await _hidden_check(factory, tar, patch, Path(args.hidden_check))
    if sealed_bundle is not None:
        report = await grade_patch(factory, resolver.tar(task.repository), sealed_bundle, patch)
        summary["grade"] = {
            "passed": report.passed,
            "applied": report.applied,
            "hidden": report.hidden.model_dump() if report.hidden else None,
            "regression": report.regression.model_dump() if report.regression else None,
            "reverted": list(report.reverted),
            "detail": report.detail,
        }
    return summary


async def _run(
    args: argparse.Namespace,
    provider: ModelProvider,
    config: ModelConfig,
    factory: DockerSandboxFactory,
    resolver: LocalRepoResolver,
    store: LocalArtifactStore | TrackingArtifactStore | InMemoryArtifactStore,
    redactor: Redactor,
    task: TaskSpec,
    bundle: HarnessBundle,
    limits: ExecutionLimits,
    header: TrajectoryHeader,
    sink: EventSink,
) -> tuple[Trajectory, RunResult]:
    """Run the agent once and assemble its trajectory (from the sink's events)."""
    loop = AgentLoop(provider, config, factory, resolver, store, redactor)
    result, info = await loop.run_detailed(task, bundle, EmptyMemoryView(), limits, sink, seed=args.seed)
    if isinstance(sink, PostgresEventSink):
        events, started_at = list(sink.events), sink.started_at
    elif isinstance(sink, CollectingSink):
        events, started_at = sink.events, info.started_at
    else:
        raise TypeError(f"unsupported sink {type(sink).__name__}")
    traj = assemble_trajectory(
        header,
        events,
        result,
        started_at=started_at,
        ended_at=info.ended_at or datetime.now(UTC),
        sandbox_image_id=info.sandbox_image_id,
        sandbox_ms=info.sandbox_ms,
    )
    return traj, result


async def replay(args: argparse.Namespace) -> dict[str, object]:
    """Re-run a stored trajectory from its recorded model responses and compare the event sequences."""
    engine = engine_for(args.db_role)
    try:
        try:
            original = await TrajectoryStore(engine).get(args.trajectory_id)
        except TrajectoryNotFoundError as exc:
            raise CliError(f"trajectory {exc} not found") from exc
        if original.outcome is None:
            raise CliError("the trajectory is not finalized (the run did not complete)")
        if original.recording_ref is None:
            raise CliError("the trajectory has no recording (it was stored without one, e.g. from a replay)")
        registry = PostgresRegistry(engine)
        try:
            bundle = await registry.get(original.agent_version_hash)
            config = await registry.model_config(original.model_config_hashes[Workload.CODER])
        except RegistryError as exc:
            raise CliError(str(exc)) from exc
    finally:
        await engine.dispose()
    task = _load_task(Path(args.tasks), original.task_id)
    if task.repository != original.repository:
        raise CliError(f"task {task.task_id} now points at {task.repository}, the run used {original.repository}")
    blobs = LocalArtifactStore(artifact_root())
    out = Path(args.out) / "replays"
    out.mkdir(parents=True, exist_ok=True)
    recording = out / f"{original.trajectory_id}.jsonl"
    recording.write_bytes(blobs.get(original.recording_ref))
    provider = ReplayProvider(recording, mode="sequential")
    header = TrajectoryHeader(
        task_id=original.task_id,
        agent_version_hash=original.agent_version_hash,
        model_config_hashes=dict(original.model_config_hashes),
        purpose=original.purpose,
        seed=original.seed,
        repository=original.repository,
        limits=original.limits,
        repeat_idx=original.repeat_idx,
    )
    args.seed = original.seed
    replayed, _ = await _run(args, provider, config, DockerSandboxFactory(SandboxSpec()),
                             _resolver(Path(args.repos), args.repos_layout), InMemoryArtifactStore(), Redactor(()),
                             task, bundle, original.limits, header, CollectingSink())  # fmt: skip
    comparison = compare_replay(original, replayed)
    recording.unlink()
    return {
        "trajectory_id": original.trajectory_id,
        **comparison.as_dict(),
        "recording_remaining": provider.remaining,
        "request_divergences": provider.divergences,
        "failed": 0 if comparison.identical and provider.remaining == 0 else 1,
    }


def _resolver(root: Path, layout: str) -> LocalRepoResolver:
    if not root.is_dir():
        raise CliError(f"repository directory not found: {root}")
    if layout == "variants":
        return LocalRepoResolver.from_variants(root)
    return LocalRepoResolver({p.name: p for p in root.iterdir() if p.is_dir()})


def _load_specs(tasks_file: Path) -> list[TaskSpec]:
    data = yaml.safe_load(tasks_file.read_text(encoding="utf-8"))
    return [TaskSpec.model_validate(raw) for raw in data.get("tasks", [])]


def bench_build(args: argparse.Namespace) -> dict[str, object]:
    try:
        manifest = build(Path(args.source), Path(args.public), Path(args.sealed), name=args.name, version=args.version)
    except AuthoringError as exc:
        raise CliError(str(exc)) from exc
    return {"benchmark": manifest.name, "version": manifest.version, "tasks": len(manifest.tasks),
            "manifest_hash": manifest.content_hash()}  # fmt: skip


async def bench_validate(args: argparse.Namespace) -> dict[str, object]:
    public, sealed = Path(args.public), Path(args.sealed)
    specs = _load_specs(public / "tasks.yaml")
    try:
        manifest = load_yaml_contract(public / "manifest.yaml", BenchmarkManifest)
        check_identity(manifest, specs, load_lock(public / "sealed.lock.json"))
    except BenchmarkIdentityError as exc:
        raise CliError(str(exc)) from exc
    if args.task:
        specs = [s for s in specs if s.task_id in set(args.task)]
    lock = load_lock(public / "sealed.lock.json")
    resolver = LocalRepoResolver.from_variants(public / "repos")
    factory = DockerSandboxFactory(SandboxSpec())
    results: dict[str, object] = {}
    for spec in specs:
        v = await validate_task(factory, resolver, spec, SealedBundle.load(sealed, spec.task_id, lock))
        results[spec.task_id] = "ok" if v.ok else list(v.problems)
        print(f"{'ok ' if v.ok else 'BAD'} {spec.task_id}", file=sys.stderr, flush=True)
    return {"validated": len(specs), "failed": sum(1 for r in results.values() if r != "ok"), "tasks": results}


async def check_provider(args: argparse.Namespace) -> dict[str, object]:
    """One tiny tool-calling request: verifies the key, the model id and the request parameters cheaply."""
    config = load_yaml_contract(Path(args.model), ModelConfig)
    if config.provider != "openai_compatible":
        raise CliError("check-provider needs a provider='openai_compatible' model config")
    provider, _ = _provider(args, config)  # key check first; nothing is sent before the budget check
    ledger = _ledger(args, config)
    worst = config.max_output_tokens * config.pricing.usd_per_mtok_completion / 1e6 + 0.001
    if ledger is not None:
        ledger.ensure_room(worst)
    request = ChatRequest(
        workload=config.workload,
        model_config_hash=config.content_hash(),
        messages=(
            ChatMessage(role="system", content="You are a connectivity check. Always answer by calling the tool."),
            ChatMessage(role="user", content="Call the `ping` tool with message set to 'ok'."),
        ),
        tools=(
            ToolSchema(
                name="ping",
                description="Reply to the connectivity check.",
                parameters={
                    "type": "object",
                    "properties": {"message": {"type": "string"}},
                    "required": ["message"],
                    "additionalProperties": False,
                },
            ),
        ),
    )
    try:
        response = await provider.complete(request)
    except ProviderError as exc:
        raise CliError(f"provider check failed: {exc}") from exc
    if ledger is not None:
        ledger.record(
            kind="check-provider",
            ref="ping",
            model_id=config.model_id,
            cost_usd=response.cost_usd,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
        )
    calls = [{"name": c.name, "arguments": c.arguments} for c in response.tool_calls]
    return {
        "ok": bool(calls) and calls[0]["name"] == "ping" and calls[0]["arguments"] is not None,
        "model_id_reported": response.model_id_reported,
        "finish_reason": response.finish_reason,
        "tool_calls": calls,
        "usage": response.usage.model_dump(),
        "cost_usd": response.cost_usd,
        "latency_ms": round(response.latency_ms),
        "budget_remaining_usd": None if ledger is None else round(ledger.remaining(), 6),
    }


def _add_budget_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--budget-usd", help="total real-provider budget (default: EVOLOOP_BUDGET_USD from .env)")
    parser.add_argument("--ledger", default="var/spend/ledger.jsonl", help="append-only spend ledger")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evoloop")
    sub = parser.add_subparsers(dest="command", required=True)
    rt = sub.add_parser("run-task", help="run one task once in the sandbox and write its trajectory")
    rt.add_argument("--task", required=True, help="task_id")
    rt.add_argument("--tasks", default="benchmarks/toy/tasks.yaml", help="YAML file with a 'tasks' list")
    rt.add_argument("--repos", default="benchmarks/toy/repos", help="directory of task repositories")
    rt.add_argument("--repos-layout", choices=["flat", "variants"], default="flat",
                    help="flat: <repos>/<repo>/; variants: <repos>/<repo>/<task>/ (EvoBench)")  # fmt: skip
    rt.add_argument("--model", required=True, help="coder ModelConfig YAML")
    rt.add_argument("--harness", default="configs/harness/v0.yaml")
    rt.add_argument("--api-key-env", help="env var holding the API key (default OPENAI_API_KEY for api.openai.com)")
    rt.add_argument("--fake-script", help="FakeScript YAML (provider='fake' only)")
    rt.add_argument("--record", help="append model responses to this JSONL file")
    rt.add_argument("--replay", help="serve model responses from this JSONL recording (sequential)")
    rt.add_argument("--hidden-check", help="toy only: pytest file run against the patch in a fresh sandbox")
    rt.add_argument("--sealed", help="sealed bundle directory: grade the final patch with the pilot grader")
    rt.add_argument("--lock", help="sealed.lock.json (default: next to --tasks)")
    rt.add_argument("--out", default="var/runs")
    rt.add_argument("--seed", type=int, default=0)
    rt.add_argument("--max-steps", type=int, default=40)
    rt.add_argument("--max-tokens", type=int, default=400_000)
    rt.add_argument("--wall-seconds", type=int, default=900)
    rt.add_argument("--max-usd", type=float, default=0.10, help="per-run cost cap (the ledger caps the total)")
    rt.add_argument("--command-timeout", type=int, default=120)
    rt.add_argument("--db", action="store_true",
                    help="store the trajectory, its artifacts and a replayable recording in Postgres")  # fmt: skip
    add_db_role_arg(rt)
    _add_budget_args(rt)

    rp = sub.add_parser("replay", help="re-run a stored trajectory from its recording and compare the events")
    rp.add_argument("trajectory_id")
    rp.add_argument("--tasks", default="benchmarks/toy/tasks.yaml")
    rp.add_argument("--repos", default="benchmarks/toy/repos")
    rp.add_argument("--repos-layout", choices=["flat", "variants"], default="flat")
    rp.add_argument("--out", default="var/runs")
    add_db_role_arg(rp)

    add_db_parsers(sub)
    add_memory_parsers(sub)
    add_experiment_parsers(sub)
    add_evolution_parsers(sub)
    add_promotion_parsers(sub)
    add_policy_parsers(sub)
    add_api_parsers(sub)

    cp = sub.add_parser("check-provider", help="one cheap request to verify the API key, model id and parameters")
    cp.add_argument("--model", required=True, help="ModelConfig YAML (provider='openai_compatible')")
    cp.add_argument("--api-key-env", default="OPENAI_API_KEY")
    _add_budget_args(cp)

    bb = sub.add_parser("bench-build", help="build a benchmark from its sealed source")
    bb.add_argument("--source", default="benchmarks/sealed/evobench-pilot/source")
    bb.add_argument("--public", default="benchmarks/evobench-pilot")
    bb.add_argument("--sealed", default="benchmarks/sealed/evobench-pilot/build")
    bb.add_argument("--name", default="evobench-pilot")
    bb.add_argument("--version", default="0.1.0")

    bv = sub.add_parser("bench-validate", help="validate every task of a built benchmark in the sandbox")
    bv.add_argument("--public", default="benchmarks/evobench-pilot")
    bv.add_argument("--sealed", default="benchmarks/sealed/evobench-pilot/build")
    bv.add_argument("--task", action="append", help="only this task (repeatable)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    load_env_file(Path(os.environ.get("EVOLOOP_ENV_FILE", ".env")))
    args = build_parser().parse_args(argv)
    try:
        if args.command == "check-provider":
            summary = asyncio.run(check_provider(args))
        elif args.command == "bench-build":
            summary = bench_build(args)
        elif args.command == "bench-validate":
            summary = asyncio.run(bench_validate(args))
        elif args.command == "db":
            summary = asyncio.run(db_command(args))
        elif args.command == "trajectories":
            summary = asyncio.run(trajectories_command(args))
        elif args.command == "analyze":
            summary = asyncio.run(analyze_command(args))
        elif args.command == "experiences":
            summary = asyncio.run(experiences_command(args))
        elif args.command == "memory":
            summary = asyncio.run(memory_command(args))
        elif args.command == "candidates":
            summary = asyncio.run(candidates_command(args))
        elif args.command == "lineage":
            summary = asyncio.run(lineage_command(args))
        elif args.command in ("pointer", "promotions", "rollback"):
            summary = asyncio.run(promotion_command(args))
        elif args.command == "policy":
            summary = asyncio.run(policy_command(args))
        elif args.command == "experiment":
            summary = asyncio.run(experiment_command(args))
        elif args.command == "api":
            summary = asyncio.run(api_command(args))
        elif args.command == "replay":
            summary = asyncio.run(replay(args))
        else:
            summary = asyncio.run(run_task(args))
    except (
        CliError,
        DbCliError,
        SealedIntegrityError,
        RepositoryError,
        BudgetExhaustedError,
        ExperimentError,
        FairnessViolationError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    return 1 if summary.get("failed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
