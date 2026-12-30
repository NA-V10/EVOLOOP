"""The candidate archive and the human approval queue (architecture.md section 4.6, ADR-024).

:meth:`CandidateArchive.record` turns a generator's proposal into an archived candidate:

1. The patch is applied to the parent under the proposal's strategy allow-list (``apply_patch``). A patch that is
   refused (a path outside the allow-list or not addressable at all, a bundle that no longer validates, a no-op)
   becomes an ``invalid`` candidate with the reason: it is kept, never dropped.
2. Risk comes from the deterministic classifier only. A valid high-risk candidate starts ``awaiting_approval``
   with a ``pending`` approval; nothing may evaluate it until a human decides.
3. The child bundle is committed to the candidate's own branch in the harness store, then registered (origin
   ``evolution``, with its commit) and linked to its parent by a lineage edge that names the candidate. The candidate
   row, the version and the edge are written in one transaction.

The database checks the same rules again (migration ``0004_m5``). The learner role may insert candidates but not
change them; approval decisions need a human operator's login (:class:`ApprovalQueue`), and every decision is
audited.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.contracts.candidate import Candidate
from evoloop.contracts.enums import ApprovalState, CandidateStatus, RiskLevel
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.ids import new_id
from evoloop.db.tables import agent_versions, candidates
from evoloop.evolution.generator import Proposal
from evoloop.evolution.harness_store import HarnessStore
from evoloop.evolution.parents import ArchiveEntry
from evoloop.evolution.patching import PatchRejectedError, apply_patch, classify_risk
from evoloop.registry.store import PostgresRegistry


class ArchiveError(ValueError):
    pass


def _candidate(row: Any) -> Candidate:
    data = dict(row.payload) | {"status": row.status, "approval_state": row.approval_state}
    return Candidate.model_validate(data)


class CandidateArchive:
    def __init__(self, engine: AsyncEngine, store: HarnessStore, *, id_factory: Callable[[], str] = new_id) -> None:
        self.engine = engine
        self.store = store
        self.registry = PostgresRegistry(engine)
        self._new_id = id_factory

    async def record(
        self,
        parent: HarnessBundle,
        proposal: Proposal,
        *,
        created_by: str,
        scope: str | None = None,
        choice_id: str | None = None,
        generation: int = 0,
        generation_cost_usd: float | None = None,
    ) -> Candidate:
        parent_hash = parent.content_hash()
        if proposal.parent_version_hash != parent_hash:
            raise ArchiveError("the proposal was made for a different parent")
        await self.registry.get(parent_hash)  # the parent must be registered (raises RegistryError)
        candidate_id = self._new_id()
        risk = classify_risk(proposal.patch)
        child: HarnessBundle | None
        try:
            child = apply_patch(parent, proposal.patch, proposal.strategy)
            reason = None
        except PatchRejectedError as exc:
            child, reason = None, str(exc)[:4000]
        if child is None:
            status, approval = CandidateStatus.INVALID, ApprovalState.NOT_REQUIRED
        elif risk is RiskLevel.HIGH:
            status, approval = CandidateStatus.AWAITING_APPROVAL, ApprovalState.PENDING
        else:
            status, approval = CandidateStatus.PROPOSED, ApprovalState.NOT_REQUIRED
        commit = None
        if child is not None:
            if self.store.commit_of(parent_hash) is None:
                self.store.commit_version(parent)
            commit = self.store.commit_version(
                child,
                parent_hash,
                candidate_id=candidate_id,
                candidate={
                    "candidate_id": candidate_id,
                    "strategy": proposal.strategy.value,
                    "patch": proposal.patch.model_dump(mode="json"),
                    "description": proposal.description,
                    "parent_version_hash": parent_hash,
                },
            )
        candidate = Candidate(
            candidate_id=candidate_id,
            choice_id=choice_id,
            parent_version_hash=parent_hash,
            child_version_hash=None if child is None else child.content_hash(),
            strategy=proposal.strategy,
            patch=proposal.patch,
            modification_description=proposal.description,
            target_failure_category=proposal.target_failure_category,
            supporting_experience_ids=proposal.supporting_experience_ids,
            expected_benefit=proposal.expected_benefit,
            expected_cost_usd=proposal.expected_cost_usd,
            generation_cost_usd=generation_cost_usd,
            regression_risks=proposal.regression_risks,
            risk_level=risk,
            approval_state=approval,
            status=status,
            invalid_reason=reason,
            git_commit=commit,
        )
        async with self.engine.begin() as conn:
            if child is not None:
                await self.registry.register(
                    child, origin="evolution", generation=generation, git_commit=commit, conn=conn
                )
            await conn.execute(
                insert(candidates).values(
                    id=candidate_id,
                    scope=scope,
                    choice_id=choice_id,
                    generation_cost_usd=generation_cost_usd,
                    parent_version_hash=parent_hash,
                    child_version_hash=candidate.child_version_hash,
                    strategy=proposal.strategy.value,
                    risk_level=risk.value,
                    approval_state=approval.value,
                    status=status.value,
                    invalid_reason=reason,
                    git_commit=commit,
                    created_by=created_by,
                    payload=candidate.model_dump(mode="json"),
                )
            )
            if child is not None:
                await self.registry.register(
                    child,
                    parent_hash,
                    origin="evolution",
                    generation=generation,
                    git_commit=commit,
                    relation="mutation",
                    candidate_id=candidate_id,
                    conn=conn,
                )
        return candidate

    async def get(self, candidate_id: str) -> Candidate:
        async with self.engine.connect() as conn:
            row = (await conn.execute(sa.select(candidates).where(candidates.c.id == candidate_id))).first()
        if row is None:
            raise ArchiveError(f"candidate {candidate_id} is not in the archive")
        return _candidate(row)

    async def find(
        self,
        *,
        scope: str | None = None,
        status: CandidateStatus | None = None,
        parent_hash: str | None = None,
        any_scope: bool = False,
    ) -> list[Candidate]:
        stmt = sa.select(candidates).order_by(candidates.c.id)
        if not any_scope:
            stmt = stmt.where(candidates.c.scope.is_not_distinct_from(scope))
        if status is not None:
            stmt = stmt.where(candidates.c.status == status.value)
        if parent_hash is not None:
            stmt = stmt.where(candidates.c.parent_version_hash == parent_hash)
        async with self.engine.connect() as conn:
            return [_candidate(r) for r in (await conn.execute(stmt)).all()]

    async def entries(
        self, roots: Sequence[str], scores: Mapping[str, float] | None = None, *, scope: str | None = None
    ) -> list[ArchiveEntry]:
        """Parent-selection pool: ``roots`` (e.g. the initial version) plus every promoted child in ``scope``, each
        with its number of candidates so far. ``scores`` must come from the evaluation plane."""
        found = await self.find(scope=scope)
        pool = list(
            dict.fromkeys([*roots, *(c.child_version_hash for c in found if c.status is CandidateStatus.PROMOTED)])
        )
        children = Counter(c.parent_version_hash for c in found)
        scores = scores or {}
        return [ArchiveEntry(h, scores.get(h), children[h]) for h in pool if h is not None]


class ApprovalQueue:
    """High-risk candidates awaiting a human decision. Use an engine logged in as the operator (owner): the learner
    and evaluation roles are refused by the database."""

    def __init__(self, engine: AsyncEngine) -> None:
        self.engine = engine

    async def pending(self) -> list[Candidate]:
        stmt = (
            sa.select(candidates)
            .where(candidates.c.approval_state == ApprovalState.PENDING.value)
            .order_by(candidates.c.id)
        )
        async with self.engine.connect() as conn:
            return [_candidate(r) for r in (await conn.execute(stmt)).all()]

    async def decide(self, candidate_id: str, *, approve: bool, note: str) -> Candidate:
        if not note.strip():
            raise ArchiveError("an approval decision needs a note (why)")
        state = ApprovalState.APPROVED if approve else ApprovalState.DENIED
        status = CandidateStatus.PROPOSED if approve else CandidateStatus.REJECTED
        async with self.engine.begin() as conn:
            done = await conn.execute(
                sa.update(candidates)
                .where(candidates.c.id == candidate_id, candidates.c.approval_state == ApprovalState.PENDING.value)
                .values(approval_state=state.value, status=status.value, approval_note=note.strip()[:2000])
            )
            if done.rowcount != 1:
                raise ArchiveError(f"candidate {candidate_id} is not awaiting approval")
            row = (await conn.execute(sa.select(candidates).where(candidates.c.id == candidate_id))).one()
        return _candidate(row)


async def version_commit(engine: AsyncEngine, version_hash: str) -> str | None:
    async with engine.connect() as conn:
        return (
            await conn.execute(
                sa.select(agent_versions.c.git_commit).where(agent_versions.c.content_hash == version_hash)
            )
        ).scalar_one_or_none()
