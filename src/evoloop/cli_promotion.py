"""CLI commands for the promotion gate's records and pointers (M6, ADR-025).

``evoloop pointer --experiment E --agent NAME``              the active version of (experiment, agent)
``evoloop promotions [--experiment E] [--agent NAME]``      promotion records (promote, reject, rollback, initialize)
``evoloop rollback --experiment E --agent NAME --reason R``  point back at the parent (or ``--to`` an ancestor)

Reading works with the learner login. A rollback is a human decision: it connects as the owner (the operator),
because the database refuses pointer moves from the learner role, and records the reason with the move.
"""

from __future__ import annotations

import argparse

from evoloop.cli_db import DbCliError, add_db_role_arg, engine_for
from evoloop.registry.store import PostgresRegistry, RegistryError


async def _agent(registry: PostgresRegistry, name: str) -> str:
    agent = await registry.agent_id(name)
    if agent is None:
        raise DbCliError(f"no agent named {name!r}")
    return agent


async def promotion_command(args: argparse.Namespace) -> dict[str, object]:
    engine = engine_for(args.db_role)
    try:
        registry = PostgresRegistry(engine)
        if args.command == "pointer":
            agent = await _agent(registry, args.agent)
            return {"experiment_id": args.experiment, "agent": args.agent,
                    "active": await registry.active(args.experiment, agent)}  # fmt: skip
        if args.command == "promotions":
            agent_id = await _agent(registry, args.agent) if args.agent else None
            records = await registry.promotions(args.experiment, agent_id)
            return {"promotions": [r.model_dump(mode="json") for r in records]}
        agent = await _agent(registry, args.agent)
        record = await registry.rollback(args.experiment, agent, args.reason, to_version_hash=args.to)
        return record.model_dump(mode="json")
    except RegistryError as exc:
        raise DbCliError(str(exc)) from exc
    finally:
        await engine.dispose()


def add_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    po = sub.add_parser("pointer", help="the active version of an (experiment, agent)")
    po.add_argument("--experiment", required=True)
    po.add_argument("--agent", required=True, help="agent name")
    add_db_role_arg(po)
    pr = sub.add_parser("promotions", help="promotion-gate records: promotions, rejections, rollbacks")
    pr.add_argument("--experiment")
    pr.add_argument("--agent", help="agent name")
    add_db_role_arg(pr)
    rb = sub.add_parser("rollback", help="point an (experiment, agent) back at an ancestor (operator login)")
    rb.add_argument("--experiment", required=True)
    rb.add_argument("--agent", required=True, help="agent name")
    rb.add_argument("--reason", required=True, help="why (recorded with the move and in the audit log)")
    rb.add_argument("--to", help="ancestor version hash (default: the parent of the active version)")
    rb.add_argument("--db-role", choices=["owner"], default="owner", help="a rollback needs the operator login")
