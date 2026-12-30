"""CLI commands for the evolution engine (M5, ADR-024).

``evoloop candidates propose --strategy ARM``   ask the improver for patches aimed at the top recurring failure
                                              pattern; each proposal is archived (valid, awaiting approval, or
                                              invalid). ``--choice ID`` uses the arm the meta-policy chose (M7)
``evoloop candidates list|show``             the archive
``evoloop candidates approve|deny ID --note``  the human decision on a high-risk candidate (operator login only)
``evoloop lineage HASH [--descendants]``      lineage edges above or below a version

Learning-plane commands connect as ``evoloop_learner``; ``approve``/``deny`` connect as the owner (the operator),
because the database refuses approval decisions from the learner and evaluation roles. Real-provider calls go
through the spend ledger. The harness store lives in ``EVOLOOP_HARNESS_STORE`` (default ``var/harness-store``).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from urllib.parse import urlsplit

from evoloop.analysis.store import ExperienceStore
from evoloop.cli_db import DbCliError, add_db_role_arg, artifact_root, engine_for
from evoloop.contracts.candidate import Candidate
from evoloop.contracts.enums import CandidateStatus, StrategyArm
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.model import ModelConfig
from evoloop.contracts.protocols import ModelProvider
from evoloop.evolution.archive import ApprovalQueue, ArchiveError, CandidateArchive
from evoloop.evolution.generator import CandidateGenerator, Evidence
from evoloop.evolution.harness_store import HarnessStore
from evoloop.experiments.catalog import load_yaml_contract
from evoloop.meta.bandit import PolicyError
from evoloop.meta.policy import PolicyStore
from evoloop.registry.store import PostgresRegistry, RegistryError
from evoloop.runtime.providers.fake import FakeProvider, FakeScript
from evoloop.runtime.providers.openai_compat import OpenAICompatibleProvider
from evoloop.runtime.spend import MeteredProvider, SpendLedger
from evoloop.trajectory.artifacts import LocalArtifactStore


def _provider(args: argparse.Namespace, config: ModelConfig) -> ModelProvider:
    if config.provider == "fake":
        if not args.fake_script:
            raise DbCliError("a provider='fake' model config needs --fake-script")
        return FakeProvider(load_yaml_contract(Path(args.fake_script), FakeScript), config)
    if config.provider != "openai_compatible":
        raise DbCliError(f"unsupported provider {config.provider!r}")
    env = args.api_key_env or ("OPENAI_API_KEY" if urlsplit(config.base_url).hostname == "api.openai.com" else None)
    key = os.environ.get(env) if env else None
    if env and not key:
        raise DbCliError(f"environment variable {env} is not set (put it in .env)")
    raw = args.budget_usd if args.budget_usd is not None else os.environ.get("EVOLOOP_BUDGET_USD")
    if raw is None:
        raise DbCliError("real-provider calls need a budget: set EVOLOOP_BUDGET_USD in .env or pass --budget-usd")
    ledger = SpendLedger(Path(args.ledger), float(raw))
    return MeteredProvider(OpenAICompatibleProvider(config, key), config, ledger, "candidates-propose")


def _summary(c: Candidate) -> dict[str, object]:
    return {
        "candidate_id": c.candidate_id,
        "strategy": c.strategy.value,
        "status": c.status.value,
        "risk_level": c.risk_level.value,
        "approval_state": c.approval_state.value,
        "parent": c.parent_version_hash,
        "child": c.child_version_hash,
        "git_commit": c.git_commit,
        "description": c.modification_description[:200],
        "invalid_reason": c.invalid_reason,
    }


async def _propose(args: argparse.Namespace) -> dict[str, object]:
    if (args.strategy is None) == (args.choice is None):
        raise DbCliError("give either --strategy or --choice")
    config = load_yaml_contract(Path(args.model), ModelConfig)
    provider = _provider(args, config)
    engine = engine_for(args.db_role)
    try:
        registry = PostgresRegistry(engine)
        scope, arm = args.scope, args.strategy
        if args.choice:
            choice = await PolicyStore(engine, LocalArtifactStore(artifact_root())).choice(args.choice)
            if scope not in (None, choice.experiment_id):
                raise DbCliError(f"choice {args.choice} belongs to experiment {choice.experiment_id}")
            scope, arm = choice.experiment_id, choice.arm.value
        if args.parent:
            parent = await registry.get(args.parent)
        else:
            parent = load_yaml_contract(Path(args.harness), HarnessBundle)
            await registry.register(parent, origin="manual")
        patterns = await ExperienceStore(engine).patterns(args.min_members, args.min_tasks, scope=scope)
        if not patterns:
            raise DbCliError("no recurring failure pattern to aim at yet (analyze and cluster train runs first)")
        top = max(patterns, key=lambda p: (len(p.task_ids), len(p.experience_ids), p.cluster_id))
        evidence = Evidence(
            category=top.category,
            experience_ids=top.experience_ids,
            task_count=len(top.task_ids),
            lesson=top.lesson,
            knowledge=tuple(p.lesson for p in patterns if p.lesson and p is not top),
        )
        outcome = await CandidateGenerator(provider, config).propose(parent, StrategyArm(arm), evidence, n=args.n)
        archive = CandidateArchive(engine, HarnessStore.open())
        recorded = [
            await archive.record(
                parent,
                p,
                created_by=f"improver:{p.model_config_hash}",
                scope=scope,
                choice_id=args.choice,
                generation_cost_usd=outcome.cost_per_proposal_usd,
            )
            for p in outcome.proposals
        ]
    except (RegistryError, PolicyError) as exc:
        raise DbCliError(str(exc)) from exc
    finally:
        await engine.dispose()
    return {
        "pattern": {"cluster_id": top.cluster_id, "category": top.category.value, "tasks": len(top.task_ids)},
        "candidates": [_summary(c) for c in recorded],
        "rejected_replies": list(outcome.rejected),
    }


async def candidates_command(args: argparse.Namespace) -> dict[str, object]:
    if args.candidates_command == "propose":
        return await _propose(args)
    engine = engine_for(args.db_role)
    try:
        if args.candidates_command in ("approve", "deny"):
            decided = await ApprovalQueue(engine).decide(
                args.candidate_id, approve=args.candidates_command == "approve", note=args.note
            )
            return _summary(decided)
        archive = CandidateArchive(engine, HarnessStore(None))
        if args.candidates_command == "show":
            c = await archive.get(args.candidate_id)
            return _summary(c) | {"patch": c.patch.model_dump(mode="json"), "expected_benefit": c.expected_benefit}
        status = CandidateStatus(args.status) if args.status else None
        found = await archive.find(scope=args.scope, status=status, any_scope=args.scope is None)
        return {"candidates": [_summary(c) for c in found]}
    except ArchiveError as exc:
        raise DbCliError(str(exc)) from exc
    finally:
        await engine.dispose()


async def lineage_command(args: argparse.Namespace) -> dict[str, object]:
    engine = engine_for(args.db_role)
    try:
        edges = await PostgresRegistry(engine).lineage(
            args.version_hash, "descendants" if args.descendants else "ancestors"
        )
    except RegistryError as exc:
        raise DbCliError(str(exc)) from exc
    finally:
        await engine.dispose()
    return {
        "version": args.version_hash,
        "direction": "descendants" if args.descendants else "ancestors",
        "edges": [vars(e) for e in edges],
    }


def add_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    ca = sub.add_parser("candidates", help="improvement candidates: propose, list, show, approve, deny")
    cas = ca.add_subparsers(dest="candidates_command", required=True)
    pr = cas.add_parser("propose", help="ask the improver for patches aimed at the top recurring failure pattern")
    pr.add_argument("--strategy", choices=[a.value for a in StrategyArm])
    pr.add_argument("--choice", help="strategy choice id: use the arm and experiment the meta-policy chose")
    pr.add_argument("--model", required=True, help="improver ModelConfig YAML")
    pr.add_argument("--parent", help="parent version hash (default: --harness, registered if needed)")
    pr.add_argument("--harness", default="configs/harness/v0.yaml")
    pr.add_argument("--scope", help="experiment id whose experiences to use")
    pr.add_argument("--n", type=int, default=1, help="number of proposals")
    pr.add_argument("--min-members", type=int, default=2)
    pr.add_argument("--min-tasks", type=int, default=2)
    pr.add_argument("--fake-script", help="FakeScript YAML (provider='fake' only)")
    pr.add_argument("--api-key-env", help="env var holding the API key (default OPENAI_API_KEY for api.openai.com)")
    pr.add_argument("--budget-usd", help="total real-provider budget (default: EVOLOOP_BUDGET_USD from .env)")
    pr.add_argument("--ledger", default="var/spend/ledger.jsonl")
    add_db_role_arg(pr)
    ls = cas.add_parser("list", help="archived candidates")
    ls.add_argument("--status", choices=[s.value for s in CandidateStatus])
    ls.add_argument("--scope")
    add_db_role_arg(ls)
    sh = cas.add_parser("show", help="one candidate with its patch")
    sh.add_argument("candidate_id")
    add_db_role_arg(sh)
    for name in ("approve", "deny"):
        de = cas.add_parser(name, help=f"{name} a high-risk candidate (operator login)")
        de.add_argument("candidate_id")
        de.add_argument("--note", required=True, help="why (recorded in the audit log)")
        de.add_argument("--db-role", choices=["owner"], default="owner", help="approval needs the operator login")
    li = sub.add_parser("lineage", help="lineage edges above (default) or below a version")
    li.add_argument("version_hash")
    li.add_argument("--descendants", action="store_true")
    add_db_role_arg(li)
