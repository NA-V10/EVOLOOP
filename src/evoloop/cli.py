"""Command-line entry point. ``evoloop run-task`` runs one task once in the Docker sandbox and writes a trajectory.

It is the M1 tool for the budget pilot (measured tokens and cost per run with a real provider) and for smoke tests.
It does not evaluate or learn anything. A run's visible-test result is reported only as what the agent saw; the
optional ``--hidden-check`` is a toy-task convenience for runtime testing, not a sealed evaluation (benchmark checks
live in the sealed store and are run only by the evaluation engine).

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

import yaml

from evoloop.contracts.enums import RunPurpose, Workload
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.model import ModelConfig
from evoloop.contracts.protocols import ModelProvider
from evoloop.contracts.sandbox import SandboxSpec
from evoloop.contracts.task import ExecutionLimits, TaskSpec
from evoloop.experiments.catalog import load_yaml_contract
from evoloop.runtime.loop import AgentLoop
from evoloop.runtime.memory_view import EmptyMemoryView
from evoloop.runtime.providers.fake import FakeProvider, FakeScript
from evoloop.runtime.providers.openai_compat import OpenAICompatibleProvider
from evoloop.runtime.providers.replay import RecordingProvider, ReplayProvider
from evoloop.runtime.redaction import Redactor
from evoloop.runtime.repos import LocalRepoResolver
from evoloop.runtime.sandbox.base import HARNESS_GIT
from evoloop.runtime.sandbox.docker import DockerSandboxFactory
from evoloop.trajectory.artifacts import LocalArtifactStore
from evoloop.trajectory.sinks import CollectingSink, TrajectoryHeader, assemble_trajectory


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
    if args.replay:
        inner = ReplayProvider(Path(args.replay), mode="sequential")
    elif config.provider == "fake":
        if not args.fake_script:
            raise CliError("a provider='fake' model config needs --fake-script")
        inner = FakeProvider(load_yaml_contract(Path(args.fake_script), FakeScript), config)
    elif config.provider == "openai_compatible":
        key = None
        if args.api_key_env:
            key = os.environ.get(args.api_key_env)
            if not key:
                raise CliError(f"environment variable {args.api_key_env} is not set")
            secrets = (key,)
        inner = OpenAICompatibleProvider(config, key)
    else:
        raise CliError(f"unsupported provider {config.provider!r}")
    if args.record:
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
    repos_root = Path(args.repos)
    resolver = LocalRepoResolver({p.name: p for p in repos_root.iterdir() if p.is_dir()})
    provider, secrets = _provider(args, config)
    out = Path(args.out)
    store = LocalArtifactStore(out / "artifacts")
    factory = DockerSandboxFactory(SandboxSpec())
    redactor = Redactor.from_environment(extra=secrets)
    loop = AgentLoop(provider, config, factory, resolver, store, redactor)
    sink = CollectingSink()
    result, info = await loop.run_detailed(task, bundle, EmptyMemoryView(), limits, sink, seed=args.seed)
    header = TrajectoryHeader(
        task_id=task.task_id,
        agent_version_hash=bundle.content_hash(),
        model_config_hashes={Workload.CODER: config.content_hash()},
        purpose=RunPurpose.PILOT,
        seed=args.seed,
        repository=task.repository,
        limits=limits,
    )
    traj = assemble_trajectory(
        header,
        sink.events,
        result,
        started_at=info.started_at,
        ended_at=info.ended_at or datetime.now(UTC),
        sandbox_image_id=info.sandbox_image_id,
        sandbox_ms=info.sandbox_ms,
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
    if args.hidden_check:
        patch = store.get(result.final_patch_ref).decode("utf-8") if result.final_patch_ref else ""
        tar = resolver.tar(task.repository)
        summary["hidden_check_passed"] = await _hidden_check(factory, tar, patch, Path(args.hidden_check))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evoloop")
    sub = parser.add_subparsers(dest="command", required=True)
    rt = sub.add_parser("run-task", help="run one task once in the sandbox and write its trajectory")
    rt.add_argument("--task", required=True, help="task_id")
    rt.add_argument("--tasks", default="benchmarks/toy/tasks.yaml", help="YAML file with a 'tasks' list")
    rt.add_argument("--repos", default="benchmarks/toy/repos", help="directory of task repositories")
    rt.add_argument("--model", required=True, help="coder ModelConfig YAML")
    rt.add_argument("--harness", default="configs/harness/v0.yaml")
    rt.add_argument("--api-key-env", help="name of the environment variable holding the provider API key")
    rt.add_argument("--fake-script", help="FakeScript YAML (provider='fake' only)")
    rt.add_argument("--record", help="append model responses to this JSONL file")
    rt.add_argument("--replay", help="serve model responses from this JSONL recording (sequential)")
    rt.add_argument("--hidden-check", help="toy only: pytest file run against the patch in a fresh sandbox")
    rt.add_argument("--out", default="var/runs")
    rt.add_argument("--seed", type=int, default=0)
    rt.add_argument("--max-steps", type=int, default=40)
    rt.add_argument("--max-tokens", type=int, default=400_000)
    rt.add_argument("--wall-seconds", type=int, default=900)
    rt.add_argument("--max-usd", type=float, default=0.50)
    rt.add_argument("--command-timeout", type=int, default=120)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = asyncio.run(run_task(args))
    except CliError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
