"""Content-addressed artifact stores (local filesystem now; S3-compatible later behind the same protocol)."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path


class ArtifactNotFoundError(KeyError):
    pass


def artifact_ref(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


class InMemoryArtifactStore:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}
        self.media_types: dict[str, str] = {}

    def put(self, data: bytes, media_type: str = "application/octet-stream") -> str:
        ref = artifact_ref(data)
        self.blobs.setdefault(ref, data)
        self.media_types.setdefault(ref, media_type)
        return ref

    def get(self, ref: str) -> bytes:
        try:
            return self.blobs[ref]
        except KeyError as exc:
            raise ArtifactNotFoundError(ref) from exc


class LocalArtifactStore:
    """Write-once files under ``root/sha256/ab/cd/<hex>``; reads verify the hash."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, ref: str) -> Path:
        algo, _, hexd = ref.partition(":")
        if algo != "sha256" or len(hexd) != 64 or any(c not in "0123456789abcdef" for c in hexd):
            raise ValueError(f"invalid artifact ref {ref!r}")
        return self.root / "sha256" / hexd[:2] / hexd[2:4] / hexd

    def put(self, data: bytes, media_type: str = "application/octet-stream") -> str:
        ref = artifact_ref(data)
        path = self._path(ref)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=path.parent)
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.replace(tmp, path)
        return ref

    def get(self, ref: str) -> bytes:
        path = self._path(ref)
        if not path.exists():
            raise ArtifactNotFoundError(ref)
        data = path.read_bytes()
        if artifact_ref(data) != ref:
            raise ValueError(f"artifact {ref} is corrupted")
        return data
