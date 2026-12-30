"""M8, offline: B0 to B4 through the experiment manager on scripted agents (tests/study_support.py), then the export
bundles and the report. One study is run for the whole module; the tests read what it left behind. Interruptions are
in ``test_experiment_resume.py``."""

from __future__ import annotations

import asyncio
import hashlib
import json
import secrets
import shutil
from collections import Counter
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine

import evoloop.experiments.analysis as analysis_module
from evoloop.db.engine import make_engine
from evoloop.db.settings import EVAL_ROLE, LEARNER_ROLE, DbSettings
from evoloop.evaluation.sealed.pilot import sealed_trajectory_store
from evoloop.experiments.analysis import analyse, render
from evoloop.experiments.export import SUMS, Bundle, export_experiment
from evoloop.experiments.overlay import with_skills
from evoloop.experiments.setup import ExperimentError
from evoloop.memory.skills import SkillStore
from evoloop.registry.store import PostgresRegistry
from evoloop.runtime.redaction import Redactor
from evoloop.trajectory.artifacts import LocalArtifactStore
from tests import factories
from tests.integration.test_db_integrity import expect_error
from tests.pg_support import PREFIX, _admin, owner_settings, requires_postgres
from tests.study_support import SEALED_MARK, SKILL, Study, study_config, study_tasks, with_study

pytestmark = requires_postgres

ARMS = ("B0", "B1", "B2", "B3", "B4")
REPOSITORIES = {t: "test-repo" for t in study_tasks() if t.startswith("test-")}


def eid(arm: str) -> str:
    return f"scripted.{arm.lower()}-s3"


@dataclass
class Finished:
    db: DbSettings
    tmp: Path
    done: dict[str, dict[str, Any]] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)
    calls: dict[str, int] = field(default_factory=dict)
    graded: list[str] = field(default_factory=list)
    bundles: dict[str, Path] = field(default_factory=dict)

    def query(self, sql: str, **params: Any) -> list[Any]:
        return self.on(None, lambda e: _rows(e, sql, params))

    def on[T](self, role: str | None, body: Callable[[AsyncEngine], Awaitable[T]]) -> T:
        async def main() -> T:
            engine = make_engine(self.db, assume_role=role) if role else make_engine(self.db)
            try:
                return await body(engine)
            finally:
                await engine.dispose()

        return asyncio.run(main())

    def export(self, arm: str, out: Path, redactor: Redactor | None = None) -> Path:
        blobs = LocalArtifactStore(self.tmp / "artifacts")
        return self.on(
            EVAL_ROLE, lambda e: export_experiment(e, blobs, eid(arm), out, redactor or Redactor(()), REPOSITORIES)
        )

    def results(self, arm: str) -> list[dict[str, Any]]:
        sql = "SELECT payload FROM sealed.experiment_results WHERE experiment_id = :e ORDER BY generation"
        return [r.payload for r in self.query(sql, e=eid(arm))]

    def rates(self, arm: str) -> list[float]:
        return [sum(e["passed"] for e in r["evaluations"]) / len(r["evaluations"]) for r in self.results(arm)]


async def _rows(engine: AsyncEngine, sql: str, params: dict[str, Any]) -> list[Any]:
    async with engine.connect() as conn:
        return list((await conn.execute(sa.text(sql), params)).all())


@pytest.fixture(scope="module")
def study(pg_template: str, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Finished]:
    settings = owner_settings()
    assert settings is not None
    name = f"{PREFIX}{secrets.token_hex(6)}"
    asyncio.run(_admin(f"CREATE DATABASE {name} TEMPLATE {pg_template}"))
    finished = Finished(settings.with_database(name), tmp_path_factory.mktemp("study"))

    async def body(s: Study) -> None:
        finished.done = await s.run(*(study_config(a) for a in ARMS))
        finished.log = s.log
        finished.calls = {"coder": s.coder.calls, "extractor": s.extractor.calls, "improver": s.improver.calls}
        finished.graded = s.grader.graded

    try:
        asyncio.run(with_study(finished.db, finished.tmp, body))
        for arm in ARMS:
            finished.bundles[arm] = finished.export(arm, finished.tmp / "exports")
        yield finished
    finally:
        asyncio.run(_admin(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)"))


# ---------------------------------------------------------------------------------------------- the runs


def test_every_baseline_runs_whole_generations_with_the_expected_outcome(study: Finished) -> None:
    assert set(study.done) == {eid(a) for a in ARMS}
    assert study.rates("B0") == [0.5, 0.5, 0.5]
    assert study.rates("B1") == [0.5, 0.5, 0.5]  # memory alone changes nothing for this agent
    assert study.rates("B2") == [0.5, 0.75, 0.75]  # the validated skill
    assert study.rates("B4") == [0.5, 0.75, 1.0]  # and then the promoted candidate
    assert study.rates("B3")[:2] == [0.5, 0.75] and study.rates("B3")[2] in (0.75, 1.0)


def test_b0_learns_nothing_and_its_unchanged_agent_is_measured_once(study: Finished) -> None:
    results = study.results("B0")
    assert [r["reused_from"] for r in results] == [None, 0, 0]
    assert results[1]["evaluations"] == results[0]["evaluations"] and results[1]["test_usd"] == 0.0
    assert {r["agent_version_hash"] for r in results} == {factories.v0_bundle().content_hash()}
    done = study.done[eid("B0")]
    assert done["learning_usd"] == 0.0 and done["exposures"] == 0 and set(done["usd_by_phase"]) == {"test"}
    assert not study.query("SELECT 1 FROM core.trajectories WHERE experiment_id = :e", e=eid("B0"))


def test_runs_are_stored_in_the_right_schema_and_every_one_is_graded(study: Finished) -> None:
    core = study.query("SELECT experiment_id, purpose, count(*) AS n FROM core.trajectories GROUP BY 1, 2")
    counts = {(r.experiment_id, r.purpose): r.n for r in core}
    assert {k for k in counts if k[0] == eid("B1")} == {(eid("B1"), "train")}
    assert counts[eid("B1"), "train"] == counts[eid("B2"), "train"] == counts[eid("B4"), "train"] == 8
    assert counts[eid("B2"), "skill_trial"] == 4  # two pairs
    sealed = study.query("SELECT experiment_id, purpose, count(*) AS n FROM sealed.trajectories GROUP BY 1, 2")
    assert {r.purpose for r in sealed} == {"test_eval", "selection_eval"}
    assert {r.experiment_id for r in sealed if r.purpose == "selection_eval"} == {eid("B3"), eid("B4")}
    assert len(study.graded) == sum(counts.values()) + sum(r.n for r in sealed)


def test_the_skill_is_validated_by_its_trial_and_moves_the_pointer_without_a_candidate(study: Finished) -> None:
    (row,) = study.query("SELECT id::text FROM core.skills WHERE scope = :e", e=eid("B4"))

    async def trials(engine: AsyncEngine) -> Any:
        return await SkillStore(engine).trials(row.id)

    (trial,) = study.on(LEARNER_ROLE, trials)
    assert trial.decision.value == "validated" and trial.invocations == 2 and trial.regressions == 0
    assert {p.task_id for p in trial.pairs} == {"trial-0", "trial-1"}

    async def promotions(engine: AsyncEngine) -> Any:
        return await PostgresRegistry(engine).promotions(eid("B4"))

    kinds = [p.kind.value for p in study.on(LEARNER_ROLE, promotions)]
    assert Counter(kinds) == {"initialize": 1, "skills": 1, "reject": 1, "promote": 1}
    assert kinds.index("initialize") == 0


def test_b4_learns_from_the_verified_reward_and_b3_takes_the_same_path(study: Finished) -> None:
    rewards = study.query(
        "SELECT c.arm, r.reward FROM core.verified_rewards r JOIN core.strategy_choices c ON c.id = r.choice_id"
        " WHERE c.experiment_id = :e ORDER BY c.generation",
        e=eid("B4"),
    )
    assert [r.arm for r in rewards] == ["semantic_consolidation", "planning_policy"]
    assert rewards[0].reward == -1.0 and rewards[1].reward > 0.2

    def steps(arm: str) -> set[str]:
        sql = "SELECT key FROM sealed.experiment_steps WHERE experiment_id = :e"
        keys = {r.key for r in study.query(sql, e=eid(arm))}
        return {"/".join(k.split("/")[:2]) for k in keys if "test/" not in k}

    assert steps("B3") == steps("B4") and "g2/evaluate" in steps("B4")
    algorithms = study.query("SELECT DISTINCT family, algorithm FROM core.learning_policies")
    assert {(r.family, r.algorithm) for r in algorithms} == {(eid("B3"), "uniform"), (eid("B4"), "lin_ts")}


def test_every_model_call_is_in_the_ledger_under_its_phase(study: Finished) -> None:
    entries = [json.loads(x) for x in (study.tmp / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(entries) == sum(study.calls.values()) and all(e["tag"].startswith("scripted.") for e in entries)
    b4 = study.done[eid("B4")]
    phases = {"train", "analyze", "extract", "trial", "improve", "select", "test"}
    assert set(b4["usd_by_phase"]) <= phases and {"extract", "trial", "improve", "select"} <= set(b4["usd_by_phase"])
    assert b4["learning_usd"] == pytest.approx(sum(v for k, v in b4["usd_by_phase"].items() if k != "test"))
    assert b4["interrupted_runs_usd"] == pytest.approx(0.0)
    curve = [r["learning_usd"] for r in study.results("B4")]
    assert curve[0] == 0.0 and curve[0] < curve[1] < curve[2] == pytest.approx(b4["learning_usd"])


def test_the_learner_can_see_neither_results_nor_test_statements(study: Finished) -> None:
    async def attack(engine: AsyncEngine) -> None:
        for table in ("experiments", "experiment_steps", "experiment_results"):
            with pytest.raises(DBAPIError) as info:
                await _rows(engine, f"SELECT * FROM sealed.{table}", {})
            assert getattr(info.value.orig, "sqlstate", None) == "42501"
        with pytest.raises(DBAPIError):
            await sealed_trajectory_store(engine).cost_of(eid("B4"))

    study.on(LEARNER_ROLE, attack)
    logged = [r.query_text for r in study.query("SELECT query_text FROM core.retrieval_logs")]
    assert any(q.startswith("sha256:") for q in logged)  # test and selection queries leave only a hash
    dump = json.dumps([list(map(str, r)) for t in ("experiences", "memory_items", "candidates", "strategy_choices")
                       for r in study.query(f"SELECT * FROM core.{t}")])  # fmt: skip
    assert not any(SEALED_MARK in q for q in logged) and SEALED_MARK not in dump
    assert "SECRET-HIDDEN-TEST-OUTPUT" not in dump
    assert '"test-' not in dump and "'test-" not in dump and '"sel-' not in dump and "'sel-" not in dump


# ---------------------------------------------------------------------------------------------- database guards


def test_the_database_refuses_false_records(study: Finished) -> None:
    e = eid("B4")
    copy = "INSERT INTO sealed.experiment_results SELECT gen_random_uuid(), experiment_id, {g}, agent_version_hash"
    copy += ", {r}, payload, now() FROM sealed.experiment_results WHERE experiment_id = '{e}' AND generation = 0"
    # a result whose payload is rewritten to match its columns, so only the guard's own checks can refuse it
    forged = (
        "INSERT INTO sealed.experiment_results"
        " (id, experiment_id, generation, agent_version_hash, reused_from, payload)"
        " SELECT n.id, '{to}', {g}, r.agent_version_hash, {reuse}, r.payload || jsonb_build_object('result_id', n.id,"
        " 'experiment_id', '{to}', 'generation', {g}, 'reused_from', {reuse}::int)"
        " FROM sealed.experiment_results r, (SELECT gen_random_uuid() AS id) n"
        " WHERE r.experiment_id = '{src}' AND r.generation = {of}"
    )
    register = (
        "INSERT INTO sealed.experiments (id, name, arm, seed, config_hash, config, plan_hash, plan, environment)"
        " SELECT 'forged', {name}, {arm}, seed, {hash}, {config}, plan_hash, plan, environment"
        " FROM sealed.experiments WHERE id = '" + e + "'"
    )
    planned = {"name": "name", "arm": "arm", "hash": "config_hash", "config": "config"}
    unplanned = {
        "name": "'other'",
        "arm": "'B3'",
        "hash": "'sha256:0'",
        "config": "config || jsonb_build_object('name', 'x')",
    }

    async def body(engine: AsyncEngine) -> None:
        await expect_error(engine, copy.format(g=7, r="NULL", e=e), "EV002", "not a planned checkpoint")
        await expect_error(engine, copy.format(g=1, r="NULL", e=e), "EV002", "does not match its columns")
        # B4's test runs reported as B1's, and B4's last checkpoint "reusing" its first although the agent changed
        await expect_error(engine, forged.format(to=eid("B1"), g=2, reuse="NULL", src=e, of=2), "EV002", "cites runs")
        await expect_error(engine, forged.format(to=e, g=2, reuse=0, src=e, of=2), "EV002", "does not repeat")
        await expect_error(engine, forged.format(to=e, g=0, reuse="NULL", src=e, of=0), "23505", "unique")
        better = forged.replace(
            "r.payload ||", "jsonb_set(r.payload, '{{evaluations,0,outcome}}', '\"agent_error\"') ||"
        )
        await expect_error(engine, better.format(to=e, g=0, reuse="NULL", src=e, of=0), "EV002", "cites runs")
        # the same agent and memory, but one outcome changed on the way; and a payload that names another generation
        await expect_error(engine, better.format(to=e, g=1, reuse=0, src=e, of=0), "EV002", "does not repeat")
        late = forged.replace("'generation', {g}", "'generation', 1")
        await expect_error(engine, late.format(to=e, g=0, reuse="NULL", src=e, of=0), "EV002", "does not match its col")
        for column, value in unplanned.items():
            forged_run = register.format(**(planned | {column: value}))
            await expect_error(engine, forged_run, "EV002", "not a run of its study plan")
        step = (
            f"INSERT INTO sealed.experiment_steps (experiment_id, key, seq, payload) VALUES ('{e}', 'late', 99, '{{}}')"
        )
        await expect_error(engine, step, "EV002", "is completed")
        async with engine.begin() as conn:
            await conn.execute(sa.text(register.format(**planned)))  # a planned run may be registered
        step = "INSERT INTO sealed.experiment_steps (experiment_id, key, seq, payload) VALUES ('forged', 'a', 2, '{}')"
        await expect_error(engine, step, "EV002", "out of order")
        for table in ("experiments", "experiment_steps", "experiment_results"):
            await expect_error(engine, f"DELETE FROM sealed.{table}", "42501", "permission denied")

    study.on(EVAL_ROLE, body)


def test_the_pointer_moves_without_a_candidate_only_to_new_validated_skills(study: Finished) -> None:
    """The study itself shows the allowed move. Everything else needs a candidate and its evaluation."""
    (agent,) = study.query("SELECT id::text FROM core.agents")

    async def forge(engine: AsyncEngine) -> tuple[str, dict[str, str]]:
        registry, skills = PostgresRegistry(engine), SkillStore(engine)
        active = await registry.active(eid("B4"), agent.id)
        assert active is not None
        harness = await registry.get(active)
        own = with_skills(harness, (await skills.snapshot(scope=eid("B4"))).snapshot_id)
        system = own.instructions.model_copy(update={"system": own.instructions.system + " Skip the tests."})
        tools = tuple(t for t in own.tools.enabled if t != "search")
        targets = {
            "other instructions": own.model_copy(update={"instructions": system}),
            "fewer tools": own.model_copy(update={"tools": own.tools.model_copy(update={"enabled": tools})}),
            "no skill in the snapshot": with_skills(harness, (await skills.snapshot(scope="nobody")).snapshot_id),
            "skills of another experiment": with_skills(harness, (await skills.snapshot(scope=eid("B2"))).snapshot_id),
            "the initial agent": factories.v0_bundle(),
        }
        for bundle in targets.values():
            await registry.register(bundle, active, origin="overlay", relation="overlay")
        return active, {name: bundle.content_hash() for name, bundle in targets.items()}

    active, targets = study.on(LEARNER_ROLE, forge)

    async def attack(engine: AsyncEngine) -> None:
        registry = PostgresRegistry(engine)
        for name, target in targets.items():
            with pytest.raises(DBAPIError, match="only a new snapshot"):
                await registry.adopt_skills(eid("B4"), agent.id, active, target, name)
        assert await registry.active(eid("B4"), agent.id) == active

    study.on(EVAL_ROLE, attack)


# ---------------------------------------------------------------------------------------------- exports


def test_an_export_is_complete_reproducible_and_free_of_hidden_test_output(study: Finished, tmp_path: Path) -> None:
    root = study.bundles["B4"]
    again = study.export("B4", tmp_path)
    assert (again / SUMS).read_bytes() == (root / SUMS).read_bytes()
    bundle = Bundle(root)
    stored = study.query(
        "SELECT (SELECT count(*) FROM core.trajectories WHERE experiment_id = :e)"
        " + (SELECT count(*) FROM sealed.trajectories WHERE experiment_id = :e) AS n", e=eid("B4"),
    )[0].n  # fmt: skip
    assert len(list(bundle.records("trajectories"))) == stored == bundle.manifest["counts"]["trajectories"]
    assert all(v > 0 for v in bundle.manifest["counts"].values())  # B4 produces every kind of record
    assert bundle.manifest["models_reported"] == ["scripted"] and bundle.manifest["deviations"] == []
    everything = b"".join(p.read_bytes() for p in root.rglob("*") if p.is_file())
    assert b"SECRET-HIDDEN-TEST-OUTPUT" not in everything and SKILL.encode() in everything
    assert any(e["evidence_ref"] for r in bundle.records("results") for e in r["payload"]["evaluations"])
    patches = {t["final_patch_ref"] for t in bundle.records("trajectories") if t["final_patch_ref"]}
    assert patches and all((root / "artifacts" / p.removeprefix("sha256:")).is_file() for p in patches)
    with pytest.raises(ExperimentError, match="never overwritten"):
        study.export("B4", tmp_path)


def test_an_export_with_a_secret_is_refused_and_nothing_is_written(study: Finished, tmp_path: Path) -> None:
    with pytest.raises(ExperimentError, match="looks like a secret"):
        study.export("B4", tmp_path, Redactor((SKILL,)))  # as if the skill's name were a known key
    assert not (tmp_path / eid("B4")).exists()


@pytest.mark.parametrize("attack", ["change", "remove", "add"])
def test_a_changed_bundle_is_refused(study: Finished, tmp_path: Path, attack: str) -> None:
    root = study.export("B0", tmp_path)
    target = root / "results.jsonl"
    if attack == "change":
        target.write_text(target.read_text(encoding="utf-8").replace('"passed": false', '"passed": true'), "utf-8")
    elif attack == "remove":
        target.unlink()
    else:
        (root / "extra.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ExperimentError, match=r"changed after the export|files differ"):
        Bundle(root)


# ---------------------------------------------------------------------------------------------- the report


def test_the_report_is_computed_from_the_bundles_alone(study: Finished) -> None:
    doc = analyse([Bundle(study.bundles[a]) for a in ARMS])
    assert doc == analyse([Bundle(study.bundles[a]) for a in reversed(ARMS)])
    assert doc["missing_runs"] == [] and doc["primary"] == ["B4-B3", "B4-B2", "B4-B0", "B2-B0"]
    arms = {a["arm"]: a for a in doc["arms"]}
    assert arms["B4"]["P_final"]["estimate"] == 1.0 and arms["B4"]["GG"]["estimate"] == 0.5
    assert arms["B0"]["GG"]["estimate"] == 0.0 and arms["B0"]["CAG_per_usd"] is None
    contrasts = {c["contrast_id"]: c for c in doc["contrasts"]}
    b4_b0 = contrasts["B4-B0"]
    assert b4_b0["delta_P"]["estimate"] == 0.5 and b4_b0["mcnemar_by_seed"] == {"3": {"gained": 2, "lost": 0, "p": 0.5}}
    assert b4_b0["p_permutation"] == 0.5 and b4_b0["p_holm"] == 1.0
    assert b4_b0["p_runs"] is None and "significant" not in b4_b0  # one seed decides nothing
    runs = {r["arm"]: r for r in doc["runs"]}
    assert runs["B4"]["evolution"]["candidates_by_status"] == {"promoted": 1, "rejected": 1}
    assert runs["B4"]["evolution"]["IAR"]["value"] == 0.5 and runs["B0"]["evolution"] is None
    assert runs["B4"]["evolution"]["choices"][0]["reward"] == -1.0
    assert runs["B2"]["KU"]["value"] is not None and runs["B1"]["KU"]["value"] is None
    text = render(doc)
    assert (
        "not evidence for or against any hypothesis" in text and "one seed" in text and "needs 2 or more seeds" in text
    )
    json.dumps(doc, allow_nan=False)


def test_an_incomplete_or_mixed_set_of_bundles_never_yields_significance(study: Finished) -> None:
    doc = analyse([Bundle(study.bundles[a]) for a in ("B0", "B2")])
    assert doc["missing_runs"] == ["b1-s3", "b3-s3", "b4-s3"]
    (only,) = doc["contrasts"]
    assert only["contrast_id"] == "B2-B0" and "significant" not in only and "p_holm" not in only
    assert "Incomplete" in render(doc) and "not decided" in render(doc)
    with pytest.raises(ExperimentError, match="twice"):
        analyse([Bundle(study.bundles["B0"])] * 2)
    with pytest.raises(ExperimentError, match="no bundles"):
        analyse([])


def as_seed(source: Path, out: Path, seed: int, plan: dict[str, Any]) -> Bundle:
    """The same bundle as if it were the run of another seed (re-signed, so it verifies)."""
    root = out / f"{source.name}-{seed}"
    shutil.copytree(source, root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    manifest["experiment"] |= {"id": root.name, "seed": seed, "plan": plan}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.name != SUMS)
    lines = [f"{hashlib.sha256((root / f).read_bytes()).hexdigest()}  {f}\n" for f in files]
    (root / SUMS).write_text("".join(lines), encoding="utf-8", newline="\n")
    return Bundle(root)


def test_significance_needs_several_seeds_and_both_tests(
    study: Finished, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = Bundle(study.bundles["B0"]).manifest["experiment"]["plan"]
    seeds = (1, 2, 3, 4)
    runs = [
        r | {"seed": s, "name": f"{r['name']}-{s}"} for r in plan["runs"] if r["arm"] in ("B0", "B4") for s in seeds
    ]
    plan |= {"runs": runs, "primary": [c for c in plan["primary"] if c["contrast_id"] == "B4-B0"]}
    bundles = [as_seed(study.bundles[a], tmp_path, s, plan) for a in ("B0", "B4") for s in seeds]

    def verdict() -> dict[str, Any]:
        doc = analyse(bundles)
        assert doc["missing_runs"] == []
        return dict(doc["contrasts"][0])

    # +50 points in every run, but on two tasks only: the runs agree, the tasks are too few
    c = verdict()
    assert c["seeds"] == list(seeds) and c["delta_P"]["n_seeds"] == 4
    assert (c["p_runs_holm"], c["p_holm"], c["significant"]) == (0.0, 0.5, False)
    monkeypatch.setattr(analysis_module, "paired_permutation", lambda *_, **__: 0.001)
    assert verdict()["significant"] is True
    monkeypatch.setattr(analysis_module, "runs_t_test", lambda _: 0.2)  # tasks agree, runs do not
    assert verdict()["significant"] is False
    last = bundles.pop()
    assert "significant" not in analyse(bundles)["contrasts"][0]
    other = as_seed(last.root, tmp_path, 9, plan | {"name": "another-study"})
    with pytest.raises(ExperimentError, match="different study plans"):
        analyse([*bundles, other])
    manifest = json.loads((last.root / "manifest.json").read_text(encoding="utf-8"))
    del manifest["test_repositories"]["test-3"]
    (last.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ExperimentError, match="not measured on the same test tasks"):
        analyse([*bundles, as_seed(last.root, tmp_path, 8, plan)])
