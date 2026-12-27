"""M5 exit criteria against Postgres: invalid or forbidden-path patches are rejected (and kept, as invalid); high-risk
patches go to human approval; lineage is queryable. The database refuses every shortcut around those rules."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.contracts.enums import ApprovalState, CandidateStatus, FailureCategory, RiskLevel, StrategyArm
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.ids import new_id
from evoloop.contracts.patch import HarnessPatch, PatchOp
from evoloop.db.engine import make_engine
from evoloop.db.settings import EVAL_ROLE, LEARNER_ROLE, DbSettings
from evoloop.db.tables import candidates
from evoloop.evolution.archive import ApprovalQueue, ArchiveError, CandidateArchive
from evoloop.evolution.generator import Proposal
from evoloop.evolution.harness_store import HarnessStore
from evoloop.evolution.parents import select_parent
from evoloop.registry.store import PostgresRegistry
from tests import factories
from tests.db_samples import register_basics
from tests.integration.test_db_integrity import expect_error, sqlstate
from tests.pg_support import requires_postgres

pytestmark = requires_postgres
V0 = factories.v0_bundle()


def proposal(
    ops: list[tuple[str, str, Any]], strategy: StrategyArm = StrategyArm.PLANNING_POLICY, parent: HarnessBundle = V0
) -> Proposal:
    return Proposal(
        parent_version_hash=parent.content_hash(),
        strategy=strategy,
        patch=HarnessPatch(ops=tuple(PatchOp(op=o, path=p, value=v) for o, p, v in ops)),  # type: ignore[arg-type]
        description="A change.",
        target_failure_category=FailureCategory.PLANNING,
        supporting_experience_ids=("exp-1",),
        expected_benefit="Better runs.",
        expected_cost_usd=0.0,
        regression_risks=(),
        model_config_hash="sha256:" + "0" * 64,
    )


Body = Callable[[AsyncEngine, AsyncEngine, AsyncEngine, CandidateArchive], Awaitable[None]]


def run(pg_db: DbSettings, tmp_path: Path, body: Body) -> None:
    async def main() -> None:
        owner = make_engine(pg_db)
        learner = make_engine(pg_db, assume_role=LEARNER_ROLE)
        evaluator = make_engine(pg_db, assume_role=EVAL_ROLE)
        try:
            await register_basics(owner)
            archive = CandidateArchive(learner, HarnessStore.open(tmp_path / "harness-store"))
            await body(owner, learner, evaluator, archive)
        finally:
            for e in (owner, learner, evaluator):
                await e.dispose()

    asyncio.run(main())


def test_valid_candidates_get_a_branch_a_version_and_queryable_lineage(pg_db: DbSettings, tmp_path: Path) -> None:
    async def body(owner: AsyncEngine, learner: AsyncEngine, evaluator: AsyncEngine, archive: CandidateArchive) -> None:
        c1 = await archive.record(V0, proposal([("replace", "/planning/max_plan_steps", 6)]), created_by="test")
        assert (c1.status, c1.risk_level, c1.approval_state) == (
            CandidateStatus.PROPOSED,
            RiskLevel.LOW,
            ApprovalState.NOT_REQUIRED,
        )
        assert c1.git_commit == archive.store.branch(c1.candidate_id) and c1.child_version_hash is not None
        child = archive.store.read(c1.git_commit, c1.child_version_hash)
        assert child.planning.max_plan_steps == 6
        registry = PostgresRegistry(learner)
        assert await registry.get(c1.child_version_hash) == child

        c2 = await archive.record(
            child,
            proposal(
                [("replace", "/workflow/max_reflections", 1), ("replace", "/workflow/reflect_on_failure", True)],
                StrategyArm.WORKFLOW,
                child,
            ),
            created_by="test",
        )
        assert c2.risk_level is RiskLevel.MEDIUM and c2.status is CandidateStatus.PROPOSED
        assert c2.child_version_hash is not None
        up = await registry.lineage(c2.child_version_hash, "ancestors")
        assert [(e.parent_hash, e.child_hash, e.candidate_id, e.depth) for e in up] == [
            (c1.child_version_hash, c2.child_version_hash, c2.candidate_id, 1),
            (V0.content_hash(), c1.child_version_hash, c1.candidate_id, 2),
        ]
        down = await registry.lineage(V0.content_hash(), "descendants")
        assert {e.candidate_id for e in down} == {c1.candidate_id, c2.candidate_id}
        assert archive.store.history(c2.git_commit or "") == [
            c2.child_version_hash,
            c1.child_version_hash,
            V0.content_hash(),
        ]
        assert [c.candidate_id for c in await archive.find(parent_hash=V0.content_hash())] == [c1.candidate_id]

        entries = await archive.entries([V0.content_hash()])
        assert [(e.version_hash, e.n_children) for e in entries] == [(V0.content_hash(), 1)]
        assert select_parent(entries, "archive", random.Random(0)).version_hash == V0.content_hash()

    run(pg_db, tmp_path, body)


def test_invalid_and_forbidden_patches_are_kept_as_invalid(pg_db: DbSettings, tmp_path: Path) -> None:
    async def body(owner: AsyncEngine, learner: AsyncEngine, evaluator: AsyncEngine, archive: CandidateArchive) -> None:
        cases = {
            "not allowed for strategy": proposal([("add", "/tools/permissions/allowed_executables/-", "curl")]),
            "not allowed for strategy planning": proposal([("replace", "/limits/max_steps", 999)]),
            "no-op": proposal([("replace", "/planning/max_plan_steps", V0.planning.max_plan_steps)]),
            "invalid": proposal([("replace", "/workflow/phases", [])], StrategyArm.WORKFLOW),
            "does not exist": proposal([("replace", "/planning/nope/deeper", 1)]),
        }
        elsewhere = V0.model_copy(update={"planning": V0.planning.model_copy(update={"max_plan_steps": 9})})
        with pytest.raises(ArchiveError, match="different parent"):  # checked before anything is looked up
            await archive.record(
                V0, proposal([("replace", "/planning/max_plan_steps", 7)], parent=elsewhere), created_by="test"
            )
        for reason, p in cases.items():
            c = await archive.record(V0, p, created_by="test")
            assert c.status is CandidateStatus.INVALID and reason in (c.invalid_reason or ""), (reason, c)
            assert c.child_version_hash is None and c.git_commit is None
            assert archive.store.branch(c.candidate_id) is None
        forbidden = (await archive.find(status=CandidateStatus.INVALID))[0]
        assert forbidden.risk_level is RiskLevel.HIGH  # a forbidden path is high risk as well as invalid
        assert len(await archive.find(status=CandidateStatus.INVALID)) == len(cases)  # nothing is dropped
        assert await PostgresRegistry(learner).lineage(V0.content_hash(), "descendants") == []

    run(pg_db, tmp_path, body)


def test_high_risk_candidates_wait_for_a_human_decision(pg_db: DbSettings, tmp_path: Path) -> None:
    async def body(owner: AsyncEngine, learner: AsyncEngine, evaluator: AsyncEngine, archive: CandidateArchive) -> None:
        widen = proposal([("add", "/tools/permissions/allowed_executables/-", "make")], StrategyArm.TOOL_POLICY)
        c = await archive.record(V0, widen, created_by="test")
        assert (c.risk_level, c.status, c.approval_state) == (
            RiskLevel.HIGH,
            CandidateStatus.AWAITING_APPROVAL,
            ApprovalState.PENDING,
        )
        assert [p.candidate_id for p in await ApprovalQueue(learner).pending()] == [c.candidate_id]
        for engine in (learner, evaluator):  # neither the learner nor the evaluation plane may decide
            with pytest.raises(DBAPIError) as info:
                await ApprovalQueue(engine).decide(c.candidate_id, approve=True, note="looks fine")
            assert sqlstate(info.value) in ("42501", "EV001")
        await expect_error(
            evaluator, f"UPDATE core.candidates SET status = 'screening' WHERE id = '{c.candidate_id}'", "EV001"
        )
        approved = await ApprovalQueue(owner).decide(c.candidate_id, approve=True, note="make is needed for builds")
        assert (approved.status, approved.approval_state) == (CandidateStatus.PROPOSED, ApprovalState.APPROVED)
        with pytest.raises(ArchiveError, match="not awaiting"):
            await ApprovalQueue(owner).decide(c.candidate_id, approve=False, note="changed my mind")
        with pytest.raises(ArchiveError, match="note"):
            await ApprovalQueue(owner).decide(c.candidate_id, approve=True, note=" ")

        drop = proposal([("remove", "/tools/enabled/0", None)], StrategyArm.TOOL_POLICY)
        d = await archive.record(V0, drop, created_by="test")
        denied = await ApprovalQueue(owner).decide(d.candidate_id, approve=False, note="list_dir is essential")
        assert (denied.status, denied.approval_state) == (CandidateStatus.REJECTED, ApprovalState.DENIED)
        async with owner.connect() as conn:
            audit = (
                await conn.execute(
                    sa.text(
                        "SELECT action, actor, details ->> 'note' FROM audit.audit_log"
                        " WHERE entity_type = 'candidate' ORDER BY id"
                    )
                )
            ).all()
        assert [(a, n) for a, _, n in audit] == [
            ("candidate.approved", "make is needed for builds"),
            ("candidate.denied", "list_dir is essential"),
        ]
        assert all(actor not in (LEARNER_ROLE, EVAL_ROLE) for _, actor, _ in audit)

    run(pg_db, tmp_path, body)


def row(c: Any, **override: Any) -> dict[str, Any]:
    payload = c.model_dump(mode="json") | override.pop("payload", {})
    values = {
        "id": c.candidate_id,
        "parent_version_hash": c.parent_version_hash,
        "child_version_hash": c.child_version_hash,
        "strategy": c.strategy.value,
        "risk_level": c.risk_level.value,
        "approval_state": c.approval_state.value,
        "status": c.status.value,
        "invalid_reason": c.invalid_reason,
        "git_commit": c.git_commit,
        "created_by": "test",
        "payload": payload,
    }
    values |= override
    for key in ("strategy", "risk_level", "approval_state", "status", "child_version_hash", "git_commit"):
        if key in override:
            payload[key] = override[key]
    return values


def test_the_database_refuses_shortcuts(pg_db: DbSettings, tmp_path: Path) -> None:
    async def body(owner: AsyncEngine, learner: AsyncEngine, evaluator: AsyncEngine, archive: CandidateArchive) -> None:
        c = await archive.record(V0, proposal([("replace", "/planning/max_plan_steps", 7)]), created_by="test")
        tools = await archive.record(
            V0,
            proposal([("replace", "/tools/enabled", list(V0.tools.enabled[1:]))], StrategyArm.TOOL_POLICY),
            created_by="test",
        )

        async def refused(values: dict[str, Any], match: str) -> None:
            fresh = new_id()
            values = values | {"id": fresh}
            values["payload"] = values["payload"] | {"candidate_id": fresh}
            with pytest.raises(DBAPIError) as info:
                async with learner.begin() as conn:
                    await conn.execute(insert(candidates).values(**values))
            assert sqlstate(info.value) == "EV002" and match in str(info.value), info.value

        # a valid candidate whose path is outside its strategy, or whose risk is understated
        await refused(row(c, strategy="episodic_retrieval"), "not editable by strategy")
        await refused(
            row(tools, risk_level="low", approval_state="not_required", status="proposed"), "understates its risk"
        )
        await refused(row(tools, approval_state="not_required", status="proposed"), "awaiting a human")
        await refused(row(c, status="promoted"), "starts as")
        await refused(row(c, payload={"risk_level": "high"}), "does not match")
        await refused(row(c, child_version_hash=V0.content_hash(), payload={}), "harness-store commit")
        await refused(
            row(tools, risk_level="medium", approval_state="not_required", status="proposed"), "understates its risk"
        )
        await refused(row(c, approval_note="pre-approved"), "no approval decision")
        await refused(row(c, payload={"patch": {"ops": []}}), "no patch ops")
        await refused(row(c, payload={"patch": {"ops": {"op": "replace"}}}), "no patch ops")
        invalid_but_pending = row(
            c,
            status="invalid",
            invalid_reason="bad patch",
            child_version_hash=None,
            git_commit=None,
            approval_state="pending",
            payload={"invalid_reason": "bad patch"},
        )
        await refused(invalid_but_pending, "never sent for approval")

        cid, tid = c.candidate_id, tools.candidate_id
        # M6: no verdict without evidence. That trigger answers first, so it is switched off (in this test's own
        # database) to show that the lifecycle guard below holds without it.
        await expect_error(evaluator, f"UPDATE core.candidates SET status = 'promoted' WHERE id = '{cid}'", "EV002")
        async with owner.begin() as conn:
            await conn.execute(sa.text("ALTER TABLE core.candidates DISABLE TRIGGER core_candidates_evidence"))

        # approval only moves pending -> approved+proposed or denied+rejected
        await expect_error(owner, f"UPDATE core.candidates SET approval_state = 'approved' WHERE id = '{cid}'", "EV001")
        await expect_error(
            owner,
            f"UPDATE core.candidates SET approval_state = 'approved', status = 'rejected' WHERE id = '{tid}'",
            "EV001",
        )

        # the trigger refuses the learner and the evaluation plane even if a grant were widened by mistake
        async def as_widened(role: str, sql: str) -> None:
            async with owner.begin() as conn:  # rolled back by the error: the grant never persists
                await conn.execute(sa.text(f"GRANT UPDATE ON core.candidates TO {role}"))
                await conn.execute(sa.text(f"SET LOCAL ROLE {role}"))
                await conn.execute(sa.text(sql))

        async def refused_despite_grant(role: str, sql: str, match: str) -> None:
            with pytest.raises(DBAPIError) as info:
                await as_widened(role, sql)
            assert sqlstate(info.value) == "EV001" and match in str(info.value), info.value

        await refused_despite_grant(
            LEARNER_ROLE, f"UPDATE core.candidates SET status = 'screening' WHERE id = '{cid}'", "learner cannot"
        )
        await refused_despite_grant(
            EVAL_ROLE,
            f"UPDATE core.candidates SET approval_state = 'approved', approval_note = 'x' WHERE id = '{tid}'",
            "human operator",
        )

        # nobody but the evaluation plane moves candidates, and only along the lifecycle
        with pytest.raises(DBAPIError) as info:
            async with learner.begin() as conn:
                await conn.execute(
                    sa.text(f"UPDATE core.candidates SET status = 'screening' WHERE id = '{c.candidate_id}'")
                )
        assert sqlstate(info.value) == "42501"

        await expect_error(evaluator, f"UPDATE core.candidates SET status = 'promoted' WHERE id = '{cid}'", "EV001")
        for status in ("screening", "confirming", "promoted"):
            async with evaluator.begin() as conn:
                await conn.execute(sa.text(f"UPDATE core.candidates SET status = '{status}' WHERE id = '{cid}'"))
        await expect_error(evaluator, f"UPDATE core.candidates SET status = 'rejected' WHERE id = '{cid}'", "EV001")
        await expect_error(owner, f"UPDATE core.candidates SET risk_level = 'high' WHERE id = '{cid}'", "EV001")
        await expect_error(owner, f"UPDATE core.candidates SET approval_note = 'x' WHERE id = '{cid}'", "EV001")
        await expect_error(owner, f"DELETE FROM core.candidates WHERE id = '{cid}'", "EV001")
        await expect_error(owner, "TRUNCATE core.candidates CASCADE", "EV001")
        # a lineage edge must match the candidate it names
        await expect_error(
            owner,
            "INSERT INTO core.agent_lineage (parent_version_id, child_version_id, candidate_id, relation)"
            " SELECT p.id, ch.id, c.id, 'mutation' FROM core.candidates c"
            " JOIN core.agent_versions p ON p.content_hash = c.child_version_hash"
            " JOIN core.agent_versions ch ON ch.content_hash = c.parent_version_hash"
            f" WHERE c.id = '{cid}'",
            "EV002",
            "does not match candidate",
        )
        async with owner.connect() as conn:
            moves = (
                (
                    await conn.execute(
                        sa.text(f"SELECT action FROM audit.audit_log WHERE entity_id = '{cid}' ORDER BY id")
                    )
                )
                .scalars()
                .all()
            )
        assert moves == ["candidate.screening", "candidate.confirming", "candidate.promoted"]

    run(pg_db, tmp_path, body)
