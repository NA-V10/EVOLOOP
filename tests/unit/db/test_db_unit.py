"""Database code that needs no server: settings, frozen migration values, table bookkeeping, artifact refs."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

import evoloop.db.sealed_tables
from evoloop.contracts.enums import RunOutcome, RunPurpose, Workload
from evoloop.db import migrate, tables
from evoloop.db.settings import DbConfigError, DbSettings
from evoloop.db.tables import CORE_PURPOSES, IMMUTABLE_TABLES, LINEAGE_RELATIONS, VERSION_ORIGINS, metadata
from evoloop.evaluation.gate import EPS
from evoloop.evolution.patching import ALLOWED_PATHS, RISK_RULES
from evoloop.trajectory.artifacts import InMemoryArtifactStore
from evoloop.trajectory.sinks import SinkError
from evoloop.trajectory.store import TrackingArtifactStore, event_artifact_refs, storage_uri
from tests import factories

SECRET = "pw-super-secret-123"  # noqa: S105 - a fake value to check it never leaks
ENV = {"EVOLOOP_PG_PASSWORD": SECRET, "EVOLOOP_DB_LEARNER_PASSWORD": "lp", "EVOLOOP_PG_PORT": "6000"}


def migration(prefix: str) -> ModuleType:
    path = next((migrate.MIGRATIONS / "versions").glob(f"{prefix}_*.py"))
    spec = importlib.util.spec_from_file_location(f"m{prefix}", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_settings_never_expose_the_password() -> None:
    s = DbSettings.from_env("owner", ENV)
    assert s.port == 6000 and s.user == "evoloop"
    for text in (repr(s), str(s), repr(s.url()), str(s.url())):
        assert SECRET not in text
    assert s.url().password == SECRET  # only on explicit request
    learner = DbSettings.from_env("learner", ENV)
    assert learner.user == "evoloop_learner" and learner.password.get_secret_value() == "lp"
    with pytest.raises(DbConfigError, match="EVOLOOP_DB_EVAL_PASSWORD is not set"):
        DbSettings.from_env("eval", ENV)
    with pytest.raises(DbConfigError, match="integer"):
        DbSettings.from_env("owner", {**ENV, "EVOLOOP_PG_PORT": "x"})


def test_frozen_migration_values_match_the_current_contracts() -> None:
    """Migrations copy enum values as literals. If a contract enum changes, this fails: write a new migration
    rather than editing an applied one."""
    m1, m2, m3, m4, m5, m6, m7 = (migration(f"000{i}") for i in range(1, 8))
    assert tuple(Workload) == m1.WORKLOADS
    assert tuple(RunOutcome) == m1.OUTCOMES
    assert m1.CORE_PURPOSES == CORE_PURPOSES
    assert m3.OLD_ORIGINS == m1.ORIGINS and m3.OLD_RELATIONS == m1.RELATIONS  # 0003 extends 0001's lists
    assert m3.ORIGINS == VERSION_ORIGINS and m3.RELATIONS_LINEAGE == LINEAGE_RELATIONS
    assert m2.KINDS == tables.EXPERIENCE_KINDS and m2.ATTRIBUTIONS == tables.ATTRIBUTIONS
    assert m2.CATEGORIES == tables.CATEGORIES and m2.HYPOTHESIS == tables.HYPOTHESIS_STATUSES
    assert m2.ANALYZERS == tables.ANALYZERS and m2.MEMORY_TYPES == tables.MEMORY_TYPES
    assert m2.MEMORY_STATUSES == tables.MEMORY_STATUSES
    assert m2.SOURCES == tables.PROVENANCE_SOURCES and m2.RELATIONS == tables.PROVENANCE_RELATIONS
    assert m2.LEARNING_PURPOSES == tables.LEARNING_PURPOSES
    assert m3.SKILL_STATUSES == tables.SKILL_STATUSES and m3.ARMS == tables.TRIAL_ARMS
    assert m3.SOURCES == tables.PROVENANCE_SOURCES and m3.RELATIONS == tables.PROVENANCE_RELATIONS
    assert m1.IMMUTABLE + m2.IMMUTABLE + m3.IMMUTABLE + m5.TABLES + m6.TABLES + m7.TABLES == IMMUTABLE_TABLES
    assert m4.STRATEGY_ARMS == tables.STRATEGY_ARMS and m4.RISK_LEVELS == tables.RISK_LEVELS
    assert m4.APPROVAL_STATES == tables.APPROVAL_STATES and m4.CANDIDATE_STATUSES == tables.CANDIDATE_STATUSES
    assert tuple((arm.value, p) for arm, prefixes in ALLOWED_PATHS.items() for p in prefixes) == tuple(
        pair
        for pair in m4.ALLOWED_PATHS
        if pair != ("skill_extraction", "/skills")  # removed by 0007
    )
    assert tuple((p, risk.value) for p, risk in RISK_RULES) == m4.RISK_RULES
    sealed = evoloop.db.sealed_tables
    assert (*m5.PROMOTION_KINDS, "skills") == tables.PROMOTION_KINDS and m5.EVAL_STAGES == sealed.EVAL_STAGES
    assert m5.DECISIONS == sealed.DECISIONS and m5.EVAL_SPLITS == sealed.EVAL_SPLITS
    assert m5.RUN_ROLES == sealed.RUN_ROLES and m5.ATTRIBUTIONS == sealed.ATTRIBUTIONS
    assert float(m5.EPS) == EPS
    assert m2.down_revision == m1.revision and m3.down_revision == m2.revision and m4.down_revision == m3.revision
    assert m5.down_revision == m4.revision
    assert m6.STRATEGY_ARMS == tables.STRATEGY_ARMS and m6.ALGORITHMS == tables.ALGORITHMS
    assert m6.POLICY_CHANGES == tables.POLICY_CHANGES and float(m6.EPS) == EPS
    assert m6.down_revision == m5.revision
    assert m7.down_revision == m6.revision and migrate.head_revision() == m7.revision


def test_purposes_are_split_between_core_and_sealed() -> None:
    sealed = evoloop.db.sealed_tables.sealed_trajectories.purposes
    assert set(CORE_PURPOSES) | set(sealed) == set(RunPurpose)
    assert not set(CORE_PURPOSES) & set(sealed)
    assert set(sealed) == {RunPurpose.SELECTION_EVAL, RunPurpose.TEST_EVAL}


def test_every_table_is_either_immutable_or_deliberately_mutable() -> None:
    mutable = {"core.agents", "core.active_pointers", "core.trajectories", "sealed.trajectories"}
    mutable |= {
        "core.experiences",
        "core.memory_items",
        "core.skills",
        "core.candidates",
    }  # status only, guarded by own triggers
    tables = {t.fullname for t in metadata.tables.values()}
    assert tables == set(IMMUTABLE_TABLES) | mutable


def test_artifact_bookkeeping() -> None:
    traj = factories.trajectory()
    refs = {r for e in traj.events for r in event_artifact_refs(e)}
    assert refs == {factories.H2}
    assert storage_uri("sha256:" + "ab" * 32) == "sha256/ab/ab/" + "ab" * 32
    store = TrackingArtifactStore(InMemoryArtifactStore())
    ref = store.put(b"hello", "text/plain")
    assert store.records[ref].size == 5 and store.records[ref].media_type == "text/plain"
    assert store.get(ref) == b"hello"

    class Lying(InMemoryArtifactStore):
        def put(self, data: bytes, media_type: str = "application/octet-stream") -> str:
            return "sha256:" + "0" * 64

    with pytest.raises(SinkError, match="returned"):
        TrackingArtifactStore(Lying()).put(b"x")


def test_migration_files_never_import_evoloop() -> None:
    for path in Path(migrate.MIGRATIONS / "versions").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "import evoloop" not in text and "from evoloop" not in text, path.name
