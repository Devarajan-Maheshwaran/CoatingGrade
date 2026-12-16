"""Content-addressed dataset paths and checksum verification helpers."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .registry import DatasetEntry, get_dataset, verify_checksum


def content_addressed_dir(url: str, root: str | Path = "artifacts/cache/datasets") -> Path:
    """Return a deterministic cache directory keyed by the download URL."""
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
    return Path(root) / digest[:2] / digest


def content_addressed_path(dataset_id: str, root: str | Path = "artifacts/cache/datasets") -> Path:
    """Return the cache location for a registered dataset's download URL."""
    entry = get_dataset(dataset_id)
    return content_addressed_dir(entry.download_url, root)


def verify_dataset_checksum(dataset_id: str, path: str | Path) -> str:
    """Verify a downloaded archive against the registry sha256 when one is set.

    Returns the computed sha256.  If the registry has ``sha256=None`` the file is
    not rejected; record the returned digest with ``cgl data register --file``.
    """
    entry: DatasetEntry = get_dataset(dataset_id)
    return verify_checksum(path, entry.sha256)
