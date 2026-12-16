"""Content-addressed frozen-feature cache (bit-identical features reused)."""
from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class FeatureCache:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def content_hash(data: Any) -> str:
        if isinstance(data, np.ndarray):
            arr = np.ascontiguousarray(data)
            return _digest(arr.tobytes())
        if isinstance(data, (bytes, bytearray)):
            return _digest(bytes(data))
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
    ) -> str:
        payload = "|".join(
            [backbone, str(int(resolution)), dataset_id, sample_id, content_hash, dtype]
        )
        return _digest(payload.encode("utf-8"))

    def path_for(self, key: str) -> Path:
        return self.root / key[:2] / key[2:4] / f"{key}.npz"

    def get(self, key: str) -> np.ndarray | None:
        path = self.path_for(key)
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as data:
            return data["features"].copy()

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
        return path

    def get_or_compute(self, key: str, compute_fn: Callable[[], np.ndarray]) -> np.ndarray:
        cached = self.get(key)
        if cached is not None:
            return cached
        arr = np.asarray(compute_fn())
        self.put(key, arr)
        return arr

    def exists(self, key: str) -> bool:
        return self.path_for(key).exists()
