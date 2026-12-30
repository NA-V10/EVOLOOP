"""``evoloop experiment``: plan, run, export and report a study (M8, ADR-027).

    evoloop experiment plan --name S --config b0.yaml ... --split SPLIT --out study.yaml     write the pre-registration
    evoloop experiment run --study study.yaml --config b0.yaml ... --split SPLIT --dry-run   checks, runs, worst cost
    evoloop experiment run --study study.yaml --config b0.yaml ... --split SPLIT             run, or resume
    evoloop experiment export --experiment ID                                                one bundle per experiment
    evoloop experiment report --bundle DIR ... --out DIR                                     every number, from bundles
    evoloop experiment package --bundle DIR ... --out DIR                                    data, report and code
    evoloop experiment verify --package DIR                                                  recompute all of it

``plan`` freezes the configurations, the split, the learning settings and the analysis. Commit the file before running:
``run`` refuses a study file that is not committed, and a working tree with changes, because the code version is part of
the result. Everything else is checked before anything is spent too: references, fairness, the plan, every sealed
bundle. ``--only NAME`` runs one experiment of the study, so several can run in parallel processes; running the same
command again resumes where an interrupted experiment stopped.

Real-provider spending is capped by the ledger (``EVOLOOP_BUDGET_USD``) and every model call is recorded in it. API
keys come only from the environment (``.env``).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

from evoloop.benchmark.identity import BenchmarkIdentityError, check_identity
from evoloop.cli_db import DbCliError, artifact_root, engine_for
from evoloop.contracts.benchmark import BenchmarkManifest
from evoloop.contracts.enums import Baseline, Workload
from evoloop.contracts.experiment import ExperimentConfig
from evoloop.contracts.model import ModelConfig
from evoloop.contracts.protocols import ModelProvider
from evoloop.contracts.study import Contrast, EnvironmentManifest, PlannedRun, StudyPlan
from evoloop.contracts.task import TaskSpec
from evoloop.evaluation.sealed.grading import load_lock
from evoloop.evaluation.sealed.pilot import SealedGrader
from evoloop.evolution.harness_store import HarnessStore
from evoloop.experiments.analysis import analyse
from evoloop.experiments.catalog import ConfigCatalog, load_yaml_contract
from evoloop.experiments.export import Bundle, export_experiment
from evoloop.experiments.manager import ApprovalRequiredError, ExperimentManager
from evoloop.experiments.package import build_package, verify_package, write_report
from evoloop.experiments.setup import ExperimentError, LearningSettings, PilotSplit, Services
from evoloop.memory.embedding import HashingEmbedder
from evoloop.memory.store import MemoryStore
from evoloop.memory.vector import QdrantIndex, QdrantSettings, VectorConfigError
from evoloop.runtime.outage import OutageError
from evoloop.runtime.providers.openai_compat import OpenAICompatibleProvider
from evoloop.runtime.redaction import Redactor
from evoloop.runtime.repos import LocalRepoResolver
from evoloop.runtime.sandbox.docker import DockerSandboxFactory
from evoloop.runtime.spend import MeteredProvider, SpendLedger
from evoloop.trajectory.artifacts import LocalArtifactStore

GRADER_IMAGE = "evoloop/grader-sandbox:1"
PRIMARY = (("B4", "B3"), ("B4", "B2"), ("B4", "B0"), ("B2", "B0"))
"""The pre-registered primary contrasts of methodology section 7."""


def planned_runs(cfg: ExperimentConfig, split: PilotSplit, settings: LearningSettings) -> dict[str, int]:
    """Upper bound on the agent runs of one configuration, by phase (repeats after environment faults excluded)."""
    schedule, generations = cfg.schedule, cfg.schedule.generations
    checkpoints = len(schedule.test_checkpoints) if cfg.learning.memory else 1  # B0's agent never changes
    runs = {"test": checkpoints * len(split.test), "train": 0, "trial": 0, "select": 0}
    if cfg.learning.memory:
        runs["train"] = min(cfg.budget.train_exposures, generations * min(schedule.train_batch, len(split.train)))
    if cfg.learning.consolidation:
        pairs = min(settings.trial_rule.min_pairs, len(split.trial))
        room = cfg.budget.train_exposures - runs["train"]
        runs["trial"] = max(0, min(room, generations * settings.skills_per_generation * 2 * pairs))
    if cfg.learning.evolution:
        rule, n = cfg.promotion, len(split.selection)
        per_candidate = 2 * min(rule.screen_tasks, n) + 2 * n * rule.confirm_repeats
        runs["select"] = generations * schedule.candidates_per_choice * per_candidate
    return runs


def _git(*argv: str) -> str:
    try:
        done = subprocess.run(["git", *argv], capture_output=True, text=True, check=False, timeout=30)  # noqa: S603, S607 - fixed argv
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ExperimentError(f"git failed: {exc}") from exc
    if done.returncode != 0:
        raise ExperimentError(f"git {argv[0]} failed: {done.stderr.strip()[:300]}")
    return done.stdout.strip()


def committed_revision(study: Path) -> str:
    """The current commit, provided the study file is in it and nothing in the working tree differs from it."""
    try:
        _git("ls-files", "--error-unmatch", "--", str(study))
    except ExperimentError as exc:
        raise ExperimentError(f"{study} is not committed: commit the study plan before running it") from exc
    if changed := _git("status", "--porcelain"):
        raise ExperimentError(f"the working tree has uncommitted changes; commit them first:\n{changed[:500]}")
    return _git("rev-parse", "HEAD")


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


def _inputs(args: argparse.Namespace) -> tuple[list[ExperimentConfig], PilotSplit, BenchmarkManifest]:
    public = Path(args.public)
    manifest = load_yaml_contract(public / "manifest.yaml", BenchmarkManifest)
    try:
        check_identity(manifest, _tasks(public / "tasks.yaml").values(), load_lock(public / "sealed.lock.json"))
    except BenchmarkIdentityError as exc:
        raise ExperimentError(str(exc)) from exc
    configs = [load_yaml_contract(Path(p), ExperimentConfig) for p in args.config]
    return configs, PilotSplit.load(Path(args.split), manifest), manifest


# ---------------------------------------------------------------------------------------------- plan


def require_pinned(kind: str, manifest: BenchmarkManifest) -> None:
    """A confirmatory study needs a benchmark whose identity covers statements and hidden tests."""
    if kind == "confirmatory" and not manifest.pinned:
        raise ExperimentError(
            f"{manifest.name} {manifest.version} does not pin its task statements and hidden tests, so it can only be "
            "used for pilots; rebuild it as a new version"
        )


def make_plan(
    name: str,
    kind: str,
    configs: Sequence[ExperimentConfig],
    split: PilotSplit,
    ablations: dict[str, str] | None = None,
) -> StudyPlan:
    """The standard plan: the primary contrasts whose arms are present, and each ablation against B4 as exploratory."""
    labels = ablations or {}
    runs = []
    for c in configs:
        arm = labels.get(c.name) if c.baseline is Baseline.ABLATION else c.baseline.value
        if arm is None or (c.name in labels and c.baseline is not Baseline.ABLATION):
            raise ExperimentError(f"{c.name}: name an ablation (and only an ablation) with --ablation {c.name}=A1")
        runs.append(PlannedRun(name=c.name, arm=arm, seed=c.seed, config_hash=c.content_hash()))
    arms = {r.arm for r in runs}

    def contrast(new: str, old: str) -> Contrast:
        return Contrast(contrast_id=f"{new}-{old}", treatment=new, control=old)

    return StudyPlan.model_validate(
        {
            "name": name,
            "kind": kind,
            "split_digest": split.digest(),
            "settings_digest": LearningSettings().digest(),
            "runs": runs,
            "primary": [contrast(a, b) for a, b in PRIMARY if {a, b} <= arms],
            "exploratory": [contrast(a, "B4") for a in sorted(set(labels.values())) if "B4" in arms],
        }
    )


def _plan(args: argparse.Namespace) -> dict[str, object]:
    configs, split, manifest = _inputs(args)
    require_pinned(args.kind, manifest)
    pairs = [a.partition("=") for a in args.ablation]
    plan = make_plan(args.name, args.kind, configs, split, {n: label for n, _, label in pairs})
    out = Path(args.out)
    if out.exists():
        raise ExperimentError(f"{out} already exists; a study plan is never overwritten")
    out.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(plan.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    return {"study": str(out), "plan_hash": plan.content_hash(), "runs": len(plan.runs), "next": "commit this file"}


# ---------------------------------------------------------------------------------------------- run


async def _run(args: argparse.Namespace) -> dict[str, object]:
    public, sealed = Path(args.public), Path(args.sealed)
    cfgs, split, manifest = _inputs(args)
    plan = load_yaml_contract(Path(args.study), StudyPlan)
    require_pinned(plan.kind, manifest)
    catalog = ConfigCatalog.load(Path(args.configs), [public / "manifest.yaml"])
    problems = [f"{c.name}: {p}" for c in cfgs for p in catalog.unresolved(c)]
    if problems:
        raise ExperimentError("unresolved references:\n  " + "\n  ".join(problems))
    settings, cfg = LearningSettings(), cfgs[0]
    bound = {w: catalog.models[cfg.models[w]] for w in (Workload.CODER, Workload.SKILL_EXTRACTOR, Workload.IMPROVER)}
    repos = LocalRepoResolver.from_variants(public / "repos")
    sandboxes = DockerSandboxFactory(cfg.sandbox)
    graders = DockerSandboxFactory(cfg.sandbox.model_copy(update={"image": GRADER_IMAGE}))
    grader = SealedGrader(graders, repos, sealed, public / "sealed.lock.json")
    ledger = SpendLedger(Path(args.ledger), 0.0) if args.dry_run else _ledger(args)
    try:
        qdrant = None if args.dry_run else QdrantSettings.from_env()
    except VectorConfigError as exc:
        raise DbCliError(str(exc)) from exc
    revision = "dry-run" if args.dry_run else committed_revision(Path(args.study))
    embedder = HashingEmbedder()
    # a dry run builds the same objects but never connects: nothing below opens a connection before the first query
    learner, evaluator = engine_for("learner"), engine_for("eval")
    client = (qdrant or QdrantSettings("http://127.0.0.1:6333")).client()
    try:
        providers: dict[Workload, ModelProvider] = {}
        secrets: list[str] = []
        for workload, config in bound.items():
            if args.dry_run or not _needs(workload, cfgs):
                providers[workload] = _Unavailable(workload)
                continue
            inner, secret = _provider(config, args.api_key_env)
            providers[workload] = MeteredProvider(inner, config, ledger, f"experiment-{workload.value}")
            secrets += secret
        index = QdrantIndex(client, embedder.embedder_id, embedder.dim, *([qdrant.prefix] if qdrant else []))
        services = Services(
            coder=providers[Workload.CODER],
            coder_config=bound[Workload.CODER],
            extractor=providers[Workload.SKILL_EXTRACTOR],
            extractor_config=bound[Workload.SKILL_EXTRACTOR],
            improver=providers[Workload.IMPROVER],
            improver_config=bound[Workload.IMPROVER],
            sandboxes=sandboxes,
            repos=repos,
            learner=learner,
            evaluator=evaluator,
            memory=MemoryStore(learner, index, embedder),
            grader=grader,
            harness_store=HarnessStore(None) if args.dry_run else HarnessStore.open(),
            blobs=LocalArtifactStore(artifact_root()),
            redactor=Redactor.from_environment(extra=secrets),
            ledger=ledger,
        )
        manager = ExperimentManager(
            services,
            catalog.harness[cfg.initial_agent_version],
            _tasks(public / "tasks.yaml"),
            split,
            list(catalog.models.values()),
            settings,
            progress=lambda line: print(line, file=sys.stderr, flush=True),
        )
        manager.preflight(plan, cfgs)
        if args.dry_run:
            runs = {c.name: planned_runs(c, split, settings) for c in cfgs}
            total = sum(sum(r.values()) for r in runs.values())
            return {
                "dry_run": True,
                "study": plan.name,
                "plan_hash": plan.content_hash(),
                "planned_runs": runs,
                "total_runs_at_most": total,
                "worst_case_usd": round(total * cfg.limits.max_usd, 4),
            }
        environment = EnvironmentManifest(
            code_commit=revision,
            code_dirty=False,
            lock_hash="sha256:" + hashlib.sha256(Path("uv.lock").read_bytes()).hexdigest(),
            benchmark_lock_hash=grader.lock_hash,
            agent_image_id=await sandboxes.image_id(),
            grader_image_id=await graders.image_id(),
            model_ids={w.value: c.model_id for w, c in bound.items()},
            pricing_versions=tuple(sorted({c.pricing.version for c in bound.values()})),
            embedder=embedder.embedder_id,
            python=sys.version.split()[0],
            platform=platform.platform(),
        )
        before = ledger.spent()
        done = await manager.run(plan, cfgs, environment, only=args.only, accept_changes=args.accept_changes)
    except (OutageError, ApprovalRequiredError) as exc:
        raise ExperimentError(f"stopped, nothing is lost: {exc}. Run the same command again to continue") from exc
    finally:
        await client.close()
        await learner.dispose()
        await evaluator.dispose()
    return {
        "completed": done,
        "spent_usd": round(ledger.spent() - before, 6),
        "budget_remaining_usd": round(ledger.remaining(), 6),
    }


def _needs(workload: Workload, configs: Sequence[ExperimentConfig]) -> bool:
    if workload is Workload.CODER:
        return True
    if workload is Workload.IMPROVER:
        return any(c.learning.evolution for c in configs)
    return any(c.learning.consolidation for c in configs)


class _Unavailable:
    """Stands in for a provider the study does not use."""

    def __init__(self, workload: Workload) -> None:
        self.workload = workload

    async def complete(self, request: Any) -> Any:
        raise ExperimentError(f"this study has no {self.workload.value} provider")


# ---------------------------------------------------------------------------------------------- export and report


async def _export(args: argparse.Namespace) -> dict[str, object]:
    engine = engine_for("eval")
    manifest = load_yaml_contract(Path(args.public) / "manifest.yaml", BenchmarkManifest)
    split = PilotSplit.load(Path(args.split), manifest)
    repository = {t.task_id: t.repository.name for t in manifest.tasks if t.task_id in split.test}
    blobs = LocalArtifactStore(artifact_root())
    try:
        roots = [
            await export_experiment(engine, blobs, e, Path(args.out), Redactor.from_environment(), repository)
            for e in args.experiment
        ]
    finally:
        await engine.dispose()
    return {"bundles": {r.name: {"path": str(r), "digest": Bundle(r).digest} for r in roots}}


def _report(args: argparse.Namespace) -> dict[str, object]:
    doc = analyse([Bundle(Path(b)) for b in args.bundle])
    out = Path(args.out)
    write_report(doc, out)
    return {"report": str(out / "report.md"), "study": doc["study"], "missing_runs": doc["missing_runs"]}


def source_archive() -> tuple[bytes, str]:
    """The committed source tree as a tar file, and its commit. Refuses uncommitted changes: they would be missing."""
    if changed := _git("status", "--porcelain"):
        raise ExperimentError(f"the working tree has uncommitted changes; commit them first:\n{changed[:500]}")
    top, commit = _git("rev-parse", "--show-toplevel"), _git("rev-parse", "HEAD")
    # without the settings, git on Windows would put CRLF line ends into the archive
    argv = ["git", "-C", top, "-c", "core.autocrlf=false", "-c", "core.eol=lf", "archive", "--format=tar", commit]
    done = subprocess.run(argv, capture_output=True, check=False, timeout=120)  # noqa: S603 - fixed argv
    if done.returncode != 0:
        raise ExperimentError(f"git archive failed: {done.stderr.decode(errors='replace').strip()[:300]}")
    return done.stdout, commit


def _package(args: argparse.Namespace) -> dict[str, object]:
    source, commit = source_archive()
    out = Path(args.out)
    package = build_package([Path(b) for b in args.bundle], source, commit, out, Redactor.from_environment())
    return {"package": str(out), **package}


async def experiment_command(args: argparse.Namespace) -> dict[str, object]:
    if args.experiment_command == "plan":
        return _plan(args)
    if args.experiment_command == "run":
        return await _run(args)
    if args.experiment_command == "export":
        return await _export(args)
    if args.experiment_command == "package":
        return _package(args)
    if args.experiment_command == "verify":
        return verify_package(Path(args.package))
    return _report(args)


def add_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    ex = sub.add_parser("experiment", help="studies: plan, run or resume, export, report, package, verify (M8, M10)")
    exs = ex.add_subparsers(dest="experiment_command", required=True)

    def inputs(p: argparse.ArgumentParser, configs: bool = True) -> None:
        if configs:
            p.add_argument("--config", action="append", required=True, help="ExperimentConfig YAML (one per run)")
        p.add_argument("--split", default="benchmarks/evobench-pilot/splits/m4-pilot.yaml")
        p.add_argument("--public", default="benchmarks/evobench-pilot")

    pl = exs.add_parser("plan", help="write the study plan (pre-registration); commit it before running")
    pl.add_argument("--name", required=True)
    pl.add_argument("--kind", choices=["confirmatory", "pilot"], default="pilot")
    pl.add_argument("--ablation", action="append", default=[], metavar="NAME=LABEL", help="e.g. b4-linucb-s1=A2")
    pl.add_argument("--out", required=True, help="study YAML to create")
    inputs(pl)

    run = exs.add_parser("run", help="run a study, or resume it")
    run.add_argument("--study", required=True, help="committed study plan")
    inputs(run)
    run.add_argument("--only", action="append", help="run only this configuration (repeatable)")
    run.add_argument("--accept-changes", metavar="REASON", help="go on although the environment changed (a deviation)")
    run.add_argument("--sealed", default="benchmarks/sealed/evobench-pilot/build")
    run.add_argument("--configs", default="configs", help="config root (harness/ and models/)")
    run.add_argument("--api-key-env", help="env var holding the API key (default OPENAI_API_KEY for api.openai.com)")
    run.add_argument("--dry-run", action="store_true", help="check everything and print the plan; run nothing")
    run.add_argument("--budget-usd", help="total real-provider budget (default: EVOLOOP_BUDGET_USD from .env)")
    run.add_argument("--ledger", default="var/spend/ledger.jsonl", help="append-only spend ledger")

    xp = exs.add_parser("export", help="export completed experiments as verifiable bundles")
    xp.add_argument("--experiment", action="append", required=True, help="experiment id (<study>.<config name>)")
    xp.add_argument("--out", default="var/exports")
    inputs(xp, configs=False)

    rp = exs.add_parser("report", help="recompute every reported number of a study from its bundles")
    rp.add_argument("--bundle", action="append", required=True, help="bundle directory (repeatable)")
    rp.add_argument("--out", required=True)

    pk = exs.add_parser(
        "package", help="put a study's bundles, report and source code into one folder others can check"
    )
    pk.add_argument("--bundle", action="append", required=True, help="bundle directory (repeatable)")
    pk.add_argument("--out", required=True, help="folder to create")

    vf = exs.add_parser("verify", help="recompute everything in a package (needs no database, Docker or API key)")
    vf.add_argument("--package", required=True, help="package directory")
