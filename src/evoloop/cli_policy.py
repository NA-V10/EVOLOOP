"""CLI commands for the REPO meta-policy (M7, ADR-026).

``evoloop policy show --experiment E [--version N]``   one policy version: its selector, seed and updates per arm
``evoloop policy history --experiment E``              every version (initial, updates, rollbacks)
``evoloop policy episodes --experiment E``             strategy choices with their candidates and verified rewards
``evoloop policy verify --experiment E``               replay the chain and compare every state hash
``evoloop policy rollback --experiment E --to-version N --reason R``   restore an earlier state (operator login)
"""

from __future__ import annotations

import argparse
from dataclasses import asdict

from evoloop.cli_db import DbCliError, add_db_role_arg, artifact_root, engine_for
from evoloop.contracts.meta import LearningPolicyRecord
from evoloop.meta.bandit import PolicyError
from evoloop.meta.history import ImprovementHistory
from evoloop.meta.policy import PolicyStore, RepoPolicy
from evoloop.trajectory.artifacts import LocalArtifactStore


def _record(r: LearningPolicyRecord) -> dict[str, object]:
    return r.model_dump(mode="json", exclude={"selector"}) | {"algorithm": r.selector.algorithm.value}


def _show(policy: RepoPolicy) -> dict[str, object]:
    return {
        "policy": _record(policy.record),
        "selector": policy.record.selector.model_dump(mode="json"),
        "seed": policy.state.seed,
        "updates": {arm.value: s.updates for arm, s in policy.state.arms.items()},
        "applied_rewards": len(policy.state.applied_rewards),
    }


async def policy_command(args: argparse.Namespace) -> dict[str, object]:
    engine = engine_for(args.db_role)
    family = args.experiment
    try:
        store = PolicyStore(engine, LocalArtifactStore(artifact_root()))
        if args.policy_command == "show":
            return _show(await store.load(family, args.version))
        if args.policy_command == "history":
            return {"experiment_id": family, "versions": [_record(r) for r in await store.history(family)]}
        if args.policy_command == "episodes":
            episodes = await ImprovementHistory(engine).episodes(family)
            return {"experiment_id": family, "episodes": [asdict(e) for e in episodes]}
        if args.policy_command == "verify":
            return {"experiment_id": family, "verified_versions": await store.verify(family)}
        return _show(await store.rollback(family, args.to_version, args.reason))
    except PolicyError as exc:
        raise DbCliError(str(exc)) from exc
    finally:
        await engine.dispose()


def add_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    po = sub.add_parser("policy", help="the REPO meta-policy: show, history, episodes, verify, rollback")
    pos = po.add_subparsers(dest="policy_command", required=True)
    for name, text in (
        ("show", "one policy version (default: the current one)"),
        ("history", "every version of an experiment's policy"),
        ("episodes", "strategy choices with their candidates and verified rewards"),
        ("verify", "replay the policy chain and compare every state hash"),
    ):
        p = pos.add_parser(name, help=text)
        p.add_argument("--experiment", required=True)
        if name == "show":
            p.add_argument("--version", type=int)
        add_db_role_arg(p)
    rb = pos.add_parser("rollback", help="restore an earlier policy state (operator login)")
    rb.add_argument("--experiment", required=True)
    rb.add_argument("--to-version", type=int, required=True)
    rb.add_argument("--reason", required=True, help="why (recorded with the version and in the audit log)")
    rb.add_argument("--db-role", choices=["owner"], default="owner", help="a rollback needs the operator login")
