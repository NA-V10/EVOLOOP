"""Task repository materialisation: deterministic tree digests and tar streams.

Repositories are plain directories (no nested .git). Their identity is ``tree_digest``: SHA-1 over the sorted
(path, size, content) of every file, excluding VCS and cache directories (modes are normalised to 0644 in the tar).
That digest is the ``commit`` recorded in ``RepositoryRef``, and the resolver refuses a directory whose content no
longer matches it.
"""

from __future__ import annotations

import hashlib
import io
import tarfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from evoloop.contracts.task import RepositoryRef

EXCLUDED_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".venv"})


class RepositoryError(ValueError):
    pass


def _files(root: Path) -> list[Path]:
    if not root.is_dir():
        raise RepositoryError(f"repository directory not found: {root}")
    out: list[Path] = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(part in EXCLUDED_DIRS for part in rel.parts) or path.suffix == ".pyc":
            continue
        if path.is_symlink():
            raise RepositoryError(f"symlinks are not allowed in task repositories: {rel}")
        if path.is_file():
            out.append(path)
    return out


def tree_digest(root: Path) -> str:
    h = hashlib.sha1(usedforsecurity=False)
    for path in _files(root):
        rel = path.relative_to(root).as_posix()
        data = path.read_bytes()
        h.update(f"{rel}\0{len(data)}\0".encode())
        h.update(data)
    return h.hexdigest()


def tar_tree(root: Path) -> bytes:
    """Deterministic tar (sorted, mtime 0, fixed owner, normalised modes)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for path in _files(root):
            data = path.read_bytes()
            info = tarfile.TarInfo(path.relative_to(root).as_posix())
            info.size = len(data)
            info.mode = 0o644
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class LocalRepoResolver:
    """Maps a ``RepositoryRef`` to a local directory whose tree digest equals ``ref.commit``.

    A repository name may have several candidate directories (one base tree per task, as in the EvoBench pilot);
    the one whose content matches the pinned digest is used.
    """

    def __init__(self, roots: Mapping[str, Path | Sequence[Path]]) -> None:
        self._roots: dict[str, tuple[Path, ...]] = {
            name: (value,) if isinstance(value, Path) else tuple(value) for name, value in roots.items()
        }
        self._digests: dict[Path, str] = {}

    @classmethod
    def from_variants(cls, root: Path) -> LocalRepoResolver:
        """``root/<repo>/<variant>/`` layout: every variant directory is a candidate tree for ``<repo>``."""
        return cls({r.name: sorted(v for v in r.iterdir() if v.is_dir()) for r in sorted(root.iterdir()) if r.is_dir()})

    def _digest(self, path: Path) -> str:
        if path not in self._digests:
            self._digests[path] = tree_digest(path)
        return self._digests[path]

    def path(self, ref: RepositoryRef) -> Path:
        candidates = self._roots.get(ref.name)
        if not candidates:
            raise RepositoryError(f"unknown repository {ref.name!r}")
        for candidate in candidates:
            if self._digest(candidate) == ref.commit:
                return candidate
        if len(candidates) == 1:
            raise RepositoryError(
                f"repository {ref.name!r} content digest {self._digest(candidates[0])} != pinned {ref.commit}"
            )
        raise RepositoryError(f"no tree of repository {ref.name!r} matches pinned digest {ref.commit}")

    def tar(self, ref: RepositoryRef) -> bytes:
        root = self.path(ref)
        # Re-check at read time: the cached digest could be stale if the directory changed since.
        digest = tree_digest(root)
        if digest != ref.commit:
            self._digests.pop(root, None)
            raise RepositoryError(f"repository {ref.name!r} content digest {digest} != pinned {ref.commit}")
        return tar_tree(root)
