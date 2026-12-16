"""Uniform Segmenter interface.  No severity head exists anywhere."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

Mask = np.ndarray


class Segmenter(ABC):
    name: str = "base"
    must_beat: bool = False
    tuning_space: dict[str, Any] = {}
    tuning_trials: int = 0
    max_epochs: int = 0
    estimated_vram_gb: float = 0.0
    backbone_name: str = "stub"
    resolution: int = 512

    @abstractmethod
    def predict(self, image: Any) -> Mask:
        """Return a binary mask for one image."""

    def predict_batch(self, images: list[Any]) -> list[Mask]:
        return [self.predict(im) for im in images]

    def probs(self, image: Any) -> np.ndarray:
        """Return per-pixel foreground probability map in [0, 1]."""
        m = np.asarray(self.predict(image)).astype(np.float32)
        return np.clip(m, 0.0, 1.0)

    def stochastic_masks(self, image: Any, k: int = 10, seed: int = 0) -> list[Mask]:
        """K stochastic masks for grade-distribution conformal.  CPU stub = deterministic copies."""
        base = self.predict(image)
        return [np.array(base, copy=True) for _ in range(int(k))]

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "must_beat": self.must_beat,
            "tuning_space": self.tuning_space,
            "tuning_trials": self.tuning_trials,
            "max_epochs": self.max_epochs,
            "estimated_vram_gb": self.estimated_vram_gb,
        }


def _to_gray(image: Any) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., :3].mean(axis=-1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D or 3-D image array, got shape {arr.shape}")
    return arr


def _threshold_mask(gray: np.ndarray, offset: float = 0.0) -> np.ndarray:
    if gray.size == 0:
        return np.zeros_like(gray, dtype=bool)
    mean = float(gray.mean())
    std = float(gray.std())
    if std == 0:
        return np.zeros_like(gray, dtype=bool)
    return gray > (mean + offset * std)
