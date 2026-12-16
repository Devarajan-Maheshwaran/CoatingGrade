"""Uniform Segmenter interface.  No severity head exists anywhere."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

Mask = np.ndarray


@dataclass
class Distribution:
    """Optional distribution over masks returned by a Segmenter."""

    samples: list[Mask] = field(default_factory=list)
    probability: np.ndarray | None = None

    @property
    def mean_mask(self) -> Mask:
        if not self.samples:
            if self.probability is None:
                return np.zeros((0, 0), dtype=np.uint8)
            return (self.probability >= 0.5).astype(np.uint8)
        return (np.mean(np.stack(self.samples, axis=0), axis=0) >= 0.5).astype(np.uint8)


class Segmenter(ABC):
    name: str = "base"
    must_beat: bool = False
    tuning_space: dict[str, Any] = {}
    tuning_trials: int = 0
    max_epochs: int = 0
    estimated_vram_gb: float = 0.0
    backbone_name: str = "stub"
    resolution: int = 512
    frozen_backbone: bool = True

    @abstractmethod
    def predict(self, image: Any) -> Mask:
        """Return a binary mask for one image."""

    def predict_batch(self, images: list[Any]) -> list[Mask]:
        if isinstance(images, np.ndarray) and images.ndim >= 2:
            return [self.predict(im) for im in images]
        return [self.predict(im) for im in images]

    def probs(self, image: Any) -> np.ndarray:
        """Return per-pixel foreground probability map in [0, 1]."""
        m = np.asarray(self.predict(image)).astype(np.float32)
        return np.clip(m, 0.0, 1.0)

    def probs_batch(self, images: list[Any]) -> list[np.ndarray]:
        return [self.probs(im) for im in images]

    def stochastic_masks(self, image: Any, k: int = 10, seed: int = 0) -> list[Mask]:
        """K deterministic copies for the CPU stub (no extra classifier)."""
        base = self.predict(image)
        return [np.array(base, copy=True) for _ in range(int(k))]

    def predict_distribution(self, image: Any, k: int = 10, seed: int = 0) -> Distribution:
        samples = self.stochastic_masks(image, k=k, seed=seed)
        return Distribution(samples=samples, probability=self.probs(image))

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "must_beat": self.must_beat,
            "backbone": self.backbone_name,
            "resolution": int(self.resolution),
            "frozen_backbone": bool(self.frozen_backbone),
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


def _sigmoid(x: np.ndarray) -> np.ndarray:
    z = np.clip(x, -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def _score_map(gray: np.ndarray, offset: float = 0.0) -> np.ndarray:
    if gray.size == 0 or float(gray.std()) == 0:
        return np.zeros_like(gray, dtype=np.float32)
    z = (gray - float(gray.mean())) / (float(gray.std()) + 1e-6)
    return _sigmoid(z - offset)


def _threshold_mask(gray: np.ndarray, offset: float = 0.0) -> np.ndarray:
    if gray.size == 0:
        return np.zeros_like(gray, dtype=bool)
    return _score_map(gray, offset) > 0.5
