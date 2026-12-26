"""Sealed-schema trajectory tables (``selection_eval``/``test_eval`` runs).

Kept in its own module so the learning plane and the trajectory collector cannot import it (import-linter). The
database enforces the same separation: the learner role has no privileges on schema ``sealed`` at all.
"""

from __future__ import annotations

from evoloop.db.tables import SEALED_PURPOSES, metadata, trajectory_tables

sealed_trajectories = trajectory_tables(metadata, "sealed", SEALED_PURPOSES)
