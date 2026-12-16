"""Pluggable artifact store backends: local | kaggle | hfhub."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .config import ArtifactStoreConfig


class ArtifactStoreError(RuntimeError):
    pass


class ArtifactStore:
    """All artifacts are written through this interface (no implicit /tmp writes)."""

    def put_bytes(self, rel_path: str, data: bytes) -> str:  # pragma: no cover - interface
        raise NotImplementedError

    def get_bytes(self, rel_path: str) -> bytes:  # pragma: no cover - interface
        raise NotImplementedError

    def exists(self, rel_path: str) -> bool:  # pragma: no cover - interface
        raise NotImplementedError

    def list(self, prefix: str = "") -> list[str]:  # pragma: no cover - interface
        raise NotImplementedError

    def put_json(self, rel_path: str, obj: Any) -> str:
        blob = json.dumps(obj, indent=2, sort_keys=True).encode("utf-8")
        return self.put_bytes(rel_path, blob)

    def get_json(self, rel_path: str) -> Any:
        return json.loads(self.get_bytes(rel_path).decode("utf-8"))


class LocalArtifactStore(ArtifactStore):
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, rel_path: str) -> Path:
        p = self.root / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def put_bytes(self, rel_path: str, data: bytes) -> str:
        path = self._path(rel_path)
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        return str(path)

    def get_bytes(self, rel_path: str) -> bytes:
        path = self.root / rel_path
        if not path.exists():
            raise FileNotFoundError(f"Artifact not found: {rel_path}")
        return path.read_bytes()

    def exists(self, rel_path: str) -> bool:
        return (self.root / rel_path).exists()

    def list(self, prefix: str = "") -> list[str]:
        base = self.root / prefix if prefix else self.root
        if not base.exists():
            return []
        return sorted(str(p.relative_to(self.root)).replace("\\", "/") for p in base.rglob("*") if p.is_file())


class KaggleArtifactStore(LocalArtifactStore):
    """Writes under /kaggle/working (override root for local simulation)."""

    def __init__(self, root: str | Path = "/kaggle/working/cgl_artifacts"):
        super().__init__(root)


class HFHubArtifactStore(ArtifactStore):
    """Hugging Face Hub backend stub.  Requires huggingface_hub + token."""

    def __init__(self, repo_id: str, root: str = "cgl_artifacts"):
        if not repo_id:
            raise ArtifactStoreError("hfhub backend requires artifact_store.repo_id")
        try:
            from huggingface_hub import HfApi  # type: ignore  # noqa: F401
        except Exception as exc:  # pragma: no cover - optional dep
            raise ArtifactStoreError(
                "hfhub backend requires huggingface_hub and an HF token; not installed."
            ) from exc
        self.repo_id = repo_id
        self.root = root

    def put_bytes(self, rel_path: str, data: bytes) -> str:  # pragma: no cover - optional
        raise ArtifactStoreError("hfhub upload stub: install huggingface_hub and configure token")

    def get_bytes(self, rel_path: str) -> bytes:  # pragma: no cover - optional
        raise ArtifactStoreError("hfhub download stub: install huggingface_hub and configure token")

    def exists(self, rel_path: str) -> bool:  # pragma: no cover - optional
        return False

    def list(self, prefix: str = "") -> list[str]:  # pragma: no cover - optional
        return []


def make_artifact_store(cfg: ArtifactStoreConfig | None = None, *, root: str | None = None) -> ArtifactStore:
    cfg = cfg or ArtifactStoreConfig()
    if root is not None:
        return LocalArtifactStore(root)
    if cfg.backend == "local":
        return LocalArtifactStore(cfg.root)
    if cfg.backend == "kaggle":
        return KaggleArtifactStore(cfg.root if cfg.root and cfg.root != "artifacts" else "/kaggle/working/cgl_artifacts")
    if cfg.backend == "hfhub":
        return HFHubArtifactStore(cfg.repo_id or "", cfg.root)
    raise ArtifactStoreError(f"Unknown artifact store backend: {cfg.backend}")
