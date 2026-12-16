"""Content-addressed frozen-feature cache.

Keyed by ``(dataset, backbone, resolution, sample_id, content_hash, dtype)``.
The key deliberately excludes seed and head, so features are reused across
seeds and across linear / UperNet heads.  Writes are atomic.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class FeatureCache:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0
        self.puts = 0

    @staticmethod
    def content_hash(data: Any) -> str:
        if isinstance(data, np.ndarray):
            arr = np.ascontiguousarray(data)
            h = hashlib.sha256()
            h.update(str(arr.shape).encode("utf-8"))
            h.update(str(arr.dtype).encode("utf-8"))
            h.update(arr.tobytes())
            return h.hexdigest()
        if isinstance(data, (bytes, bytearray)):
            return _digest(bytes(data))
        if isinstance(data, (str, Path)):
            path = Path(data)
            if path.is_file():
                return _digest(path.read_bytes())
        return _digest(str(data).encode("utf-8"))

    @staticmethod
    def make_key(
        *,
        backbone: str,
        resolution: int,
        dataset_id: str,
        sample_id: str,
        content_hash: str = "",
        dtype: str = "float32",
        head: str | None = None,  # ignored: features are shared across heads
        seed: int | None = None,  # ignored: features are shared across seeds
    ) -> str:
        payload = "|".join(
            [
                str(backbone),
                str(int(resolution)),
                str(dataset_id),
                str(sample_id),
                str(content_hash),
                str(dtype),
            ]
        )
        return _digest(payload.encode("utf-8"))

    def dataset_dir(self, dataset_id: str, backbone: str, resolution: int) -> Path:
        return self.root / str(dataset_id) / str(backbone) / f"r{int(resolution)}"

    def path_for(self, key: str) -> Path:
        return self.root / key[:2] / key[2:4] / f"{key}.npz"

    def get(self, key: str) -> np.ndarray | None:
        path = self.path_for(key)
        if not path.exists():
            self.misses += 1
            return None
        with np.load(path, allow_pickle=False) as data:
            arr = data["features"].copy()
        self.hits += 1
        return arr

    def put(self, key: str, array: np.ndarray) -> Path:
        path = self.path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        arr = np.ascontiguousarray(np.asarray(array))
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".npz")
        os.close(fd)
        try:
            np.savez(tmp_name, features=arr)
            os.replace(tmp_name, path)
        finally:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
        self.puts += 1
        return path

    def get_or_compute(self, key: str, compute_fn: Callable[[], np.ndarray]) -> np.ndarray:
        cached = self.get(key)
        if cached is not None:
            return cached
        arr = np.asarray(compute_fn(), dtype=np.float32)
        self.put(key, arr)
        return arr

    def exists(self, key: str) -> bool:
        return self.path_for(key).exists()

    def stats(self) -> dict[str, int | str]:
        return {
            "root": str(self.root),
            "hits": int(self.hits),
            "misses": int(self.misses),
            "puts": int(self.puts),
        }


def precompute_frozen_features(
    cache: FeatureCache,
    samples: Iterable[Any],
    *,
    backbone: str,
    resolution: int,
    dataset_id: str,
    extract_fn: Callable[[Any], np.ndarray],
    dtype: str = "float32",
) -> dict[str, np.ndarray]:
    """Precompute and cache features per (dataset, backbone, resolution)."""
    out: dict[str, np.ndarray] = {}
    for i, sample in enumerate(samples):
        sid = str(getattr(sample, "sample_id", "") or f"sample_{i}")
        content = getattr(sample, "image", None)
        if content is None:
            content = sid
        chash = cache.content_hash(content)
        key = cache.make_key(
            backbone=backbone,
            resolution=resolution,
            dataset_id=dataset_id,
            sample_id=sid,
            content_hash=chash,
            dtype=dtype,
            head="none",
            seed=0,
        )
        out[sid] = cache.get_or_compute(key, lambda s=sample: extract_fn(s))
    return out
