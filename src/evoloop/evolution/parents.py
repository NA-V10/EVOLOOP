"""Parent selection over the archive (architecture.md section 4.6, ADR-024).

Every archived version is an :class:`ArchiveEntry`: its hash, its verified score (``None`` until the evaluation plane
has scored it; scores come only from evaluation comparisons, never from a generator's prediction) and how many
candidates have already been made from it. Three rules, all deterministic for a given ``random.Random``:

* ``best``: the highest score; ties go to fewer children, then the smaller hash.
* ``tournament``: draw ``size`` entries without replacement, the best of them wins (same order as ``best``).
* ``archive``: sample with weight ``(score + floor) / (1 + n_children)``. Every entry keeps a positive weight, so
  low-scoring stepping stones stay reachable, and heavily expanded parents are tried less.

Unscored entries count as score 0.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

ParentRule = Literal["best", "tournament", "archive"]
SCORE_FLOOR: Final = 0.05
TOURNAMENT_SIZE: Final = 3


class ParentSelectionError(ValueError):
    pass


@dataclass(frozen=True)
class ArchiveEntry:
    version_hash: str
    score: float | None
    n_children: int

    @property
    def value(self) -> float:
        return 0.0 if self.score is None else self.score


def _rank(e: ArchiveEntry) -> tuple[float, int, str]:
    return (-e.value, e.n_children, e.version_hash)


def archive_weights(entries: Sequence[ArchiveEntry], floor: float = SCORE_FLOOR) -> list[float]:
    return [(max(0.0, e.value) + floor) / (1 + e.n_children) for e in entries]


def select_parent(
    entries: Sequence[ArchiveEntry],
    rule: ParentRule,
    rng: random.Random,
    *,
    tournament_size: int = TOURNAMENT_SIZE,
    floor: float = SCORE_FLOOR,
) -> ArchiveEntry:
    if not entries:
        raise ParentSelectionError("the archive is empty")
    if len({e.version_hash for e in entries}) != len(entries):
        raise ParentSelectionError("duplicate archive entries")
    if any(e.n_children < 0 or (e.score is not None and not 0.0 <= e.score <= 1.0) for e in entries):
        raise ParentSelectionError("scores are pass rates in [0, 1] and child counts are non-negative")
    ordered = sorted(entries, key=lambda e: e.version_hash)  # input order never matters
    if rule == "best":
        return min(ordered, key=_rank)
    if rule == "tournament":
        if tournament_size < 1:
            raise ParentSelectionError("tournament size must be at least 1")
        drawn = rng.sample(ordered, min(tournament_size, len(ordered)))
        return min(drawn, key=_rank)
    if rule == "archive":
        if floor <= 0:
            raise ParentSelectionError("the score floor must be positive, or stepping stones become unreachable")
        return rng.choices(ordered, weights=archive_weights(ordered, floor), k=1)[0]
    raise ParentSelectionError(f"unknown parent selection rule {rule!r}")
