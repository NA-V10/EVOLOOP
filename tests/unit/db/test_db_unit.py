"""Database code that needs no server: settings, frozen migration values, table bookkeeping, artifact refs."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

import evoloop.db.sealed_tables
from evoloop.contracts.enums import RunOutcome, RunPurpose, Workload
from evoloop.db import migrate
from evoloop.db.settings import DbConfigError, DbSettings
from evoloop.db.tables import CORE_PURPOSES, IMMUTABLE_TABLES, LINEAGE_RELATIONS, VERSION_ORIGINS, metadata
from evoloop.trajectory.artifacts import InMemoryArtifactStore
from evoloop.trajectory.sinks import SinkError
from evoloop.trajectory.store import TrackingArtifactStore, event_artifact_refs, storage_uri
from tests import factories

SECRET = "pw-super-secret-123"  # noqa: S105 - a fake value to check it never leaks
ENV = {"EVOLOOP_PG_PASSWORD": SECRET, "EVOLOOP_DB_LEARNER_PASSWORD": "lp", "EVOLOOP_PG_PORT": "6000"}


def migration() -> ModuleType:
    path = next((migrate.MIGRATIONS / "versions").glob("0001_*.py"))
    spec = importlib.util.spec_from_file_location("m0001", path)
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
    """The first migration copies enum values as literals. If a contract enum changes, this fails: write a new
    migration rather than editing an applied one."""
    m = migration()
    assert tuple(Workload) == m.WORKLOADS
    assert tuple(RunOutcome) == m.OUTCOMES
    assert m.CORE_PURPOSES == CORE_PURPOSES
    assert m.ORIGINS == VERSION_ORIGINS and m.RELATIONS == LINEAGE_RELATIONS
    assert m.IMMUTABLE == IMMUTABLE_TABLES
    assert migrate.head_revision() == m.revision


def test_purposes_are_split_between_core_and_sealed() -> None:
    sealed = evoloop.db.sealed_tables.sealed_trajectories.purposes
    assert set(CORE_PURPOSES) | set(sealed) == set(RunPurpose)
    assert not set(CORE_PURPOSES) & set(sealed)
    assert set(sealed) == {RunPurpose.SELECTION_EVAL, RunPurpose.TEST_EVAL}


def test_every_table_is_either_immutable_or_deliberately_mutable() -> None:
    mutable = {"core.agents", "core.active_pointers", "core.trajectories", "sealed.trajectories"}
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
