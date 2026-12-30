"""The experiment's durable record: registration, step journal and checkpoint results (ADR-027).

The manager runs an experiment as a sequence of named steps. :meth:`ExperimentLog.step` runs a step once and stores
what it returned; when an interrupted experiment is resumed, the manager takes the same path and every finished step
answers from the journal, so nothing is run or paid for twice. A step interrupted in the middle runs again, so steps
are small and their effects are safe to repeat.

Everything is stored in the sealed schema through the evaluation role: the learner sees no schedule and no result.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncEngine

from evoloop.contracts.experiment import ExperimentConfig
from evoloop.contracts.study import CheckpointResult, EnvironmentManifest, PlannedRun, StudyPlan
from evoloop.db.sealed_tables import experiment_results, experiment_steps, experiments
from evoloop.experiments.setup import ExperimentError

COMPLETED = "completed"
Step = dict[str, Any]


class ExperimentLog:
    def __init__(self, engine: AsyncEngine, experiment_id: str) -> None:
        self.engine = engine
        """Connected as the evaluation role."""
        self.experiment_id = experiment_id
        self.steps: dict[str, Step] = {}

    @asynccontextmanager
    async def lock(self) -> AsyncIterator[None]:
        """One process at a time per experiment (a session lock: it goes away with the process)."""
        key = sa.func.hashtextextended(f"experiment:{self.experiment_id}", 0)
        async with self.engine.connect() as conn:
            conn = await conn.execution_options(isolation_level="AUTOCOMMIT")
            if not (await conn.execute(sa.select(sa.func.pg_try_advisory_lock(key)))).scalar_one():
                raise ExperimentError(f"experiment {self.experiment_id} is already running in another process")
            try:
                yield
            finally:
                await conn.execute(sa.select(sa.func.pg_advisory_unlock(key)))

    async def open(
        self,
        run: PlannedRun,
        config: ExperimentConfig,
        plan: StudyPlan,
        environment: EnvironmentManifest,
        *,
        accept_changes: str | None = None,
    ) -> None:
        """Register the experiment, or load its journal if it exists. The plan and configuration can never differ.
        A changed environment is refused, against this experiment and every other one of the study, unless
        ``accept_changes`` says why; the change is then journaled and exported as a deviation."""
        env = environment.model_dump(mode="json")
        async with self.engine.begin() as conn:
            row = (await conn.execute(sa.select(experiments).where(experiments.c.id == self.experiment_id))).first()
            if row is None:
                others = await conn.execute(
                    sa.select(experiments.c.id, experiments.c.environment).where(
                        experiments.c.plan_hash == plan.content_hash()
                    )
                )
                known = {str(o.id): dict(o.environment) for o in others}
                await conn.execute(
                    sa.insert(experiments).values(
                        id=self.experiment_id,
                        name=run.name,
                        arm=run.arm,
                        seed=run.seed,
                        config_hash=config.content_hash(),
                        config=config.model_dump(mode="json"),
                        plan_hash=plan.content_hash(),
                        plan=plan.model_dump(mode="json"),
                        environment=env,
                    )
                )
            else:
                if (row.config_hash, row.plan_hash) != (config.content_hash(), plan.content_hash()):
                    raise ExperimentError(f"experiment {self.experiment_id} was registered with another plan or config")
                known = {self.experiment_id: dict(row.environment)}
            stored = await conn.execute(
                sa.select(experiment_steps.c.key, experiment_steps.c.payload)
                .where(experiment_steps.c.experiment_id == self.experiment_id)
                .order_by(experiment_steps.c.seq)
            )
            self.steps = {str(s.key): dict(s.payload) for s in stored}
            accepted = [s["environment"] for k, s in self.steps.items() if k.startswith("environment/")]
            changed = sorted(
                {k for old in known.values() if env not in (old, *accepted) for k in env if env[k] != old.get(k)}
            )
            if changed and not accept_changes:
                raise ExperimentError(
                    f"the environment differs from the rest of the study in {', '.join(changed)}; restore it, or "
                    "accept the change with a reason (it is reported as a deviation)"
                )
        if changed:
            step = {"environment": env, "changed": changed, "reason": accept_changes}
            await self._write(f"environment/{len(accepted) + 1}", step)

    @property
    def completed(self) -> bool:
        return COMPLETED in self.steps

    async def step(self, key: str, run: Callable[[], Awaitable[Step]]) -> Step:
        if key not in self.steps:
            await self._write(key, await run())
        return self.steps[key]

    async def _write(self, key: str, payload: Step) -> None:
        async with self.engine.begin() as conn:
            await conn.execute(
                sa.insert(experiment_steps).values(
                    experiment_id=self.experiment_id, key=key, seq=len(self.steps) + 1, payload=payload
                )
            )
        self.steps[key] = payload

    async def results(self) -> list[CheckpointResult]:
        r = experiment_results.c
        stmt = sa.select(r.payload).where(r.experiment_id == self.experiment_id).order_by(r.generation)
        async with self.engine.connect() as conn:
            return [CheckpointResult.model_validate(p) for p in (await conn.execute(stmt)).scalars()]

    async def record(self, result: CheckpointResult) -> None:
        async with self.engine.begin() as conn:
            await conn.execute(
                sa.insert(experiment_results).values(
                    id=result.result_id,
                    experiment_id=result.experiment_id,
                    generation=result.generation,
                    agent_version_hash=result.agent_version_hash,
                    reused_from=result.reused_from,
                    payload=result.model_dump(mode="json"),
                )
            )
