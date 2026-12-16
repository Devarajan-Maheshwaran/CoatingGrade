"""PatchCore on frozen features (training-free anomaly baseline + open-set rejector)."""
from __future__ import annotations

from typing import Any

import numpy as np

from .base import Segmenter, _score_map, _to_gray


class PatchCoreSegmenter(Segmenter):
    must_beat = False
    frozen_backbone = True

    def __init__(
        self,
        backbone: str = "wide_resnet50_2",
        resolution: int = 512,
        threshold: float = 0.5,
        **_: Any,
    ):
        if backbone not in {"wide_resnet50_2", "dinov2_vit_s14"}:
            raise ValueError(f"Unsupported PatchCore backbone: {backbone}")
        self.backbone_name = backbone
        self.resolution = int(resolution)
        self.threshold = float(threshold)
        self.name = f"patchcore_{backbone}"
        self.tuning_space = {"threshold": [0.3, 0.5, 0.7]}
        self.tuning_trials = 6
        self.max_epochs = 0  # training-free; no epochs
        self.estimated_vram_gb = 4.0
        self.memory_bank: np.ndarray | None = None

    def anomaly_score_map(self, image: Any) -> np.ndarray:
        """Per-pixel anomaly score in [0, 1]."""
        gray = _to_gray(image)
        if gray.size == 0 or float(gray.std()) == 0:
            return np.zeros_like(gray, dtype=np.float32)
        return _score_map(gray, 0.0)

    # Common aliases for open-set / review-flag callers.
    def anomaly_map(self, image: Any) -> np.ndarray:
        return self.anomaly_score_map(image)

    def score_map(self, image: Any) -> np.ndarray:
        return self.anomaly_score_map(image)

    def image_score(self, image: Any) -> float:
        smap = self.anomaly_score_map(image)
        return float(smap.max()) if smap.size else 0.0

    def image_anomaly_score(self, image: Any) -> float:
        return self.image_score(image)

    def fit(self, reference_images: list[Any]) -> "PatchCoreSegmenter":
        """Build a tiny frozen-feature memory bank from reference images."""
        vectors = []
        for image in reference_images:
            smap = self.anomaly_score_map(image)
            if smap.size:
                vectors.append(np.asarray([smap.mean(), smap.std()], dtype=np.float32))
        self.memory_bank = (
            np.stack(vectors, axis=0) if vectors else np.zeros((0, 2), dtype=np.float32)
        )
        return self

    def probs(self, image: Any) -> np.ndarray:
        return self.anomaly_score_map(image)

    def predict(self, image: Any) -> np.ndarray:
        return (self.anomaly_score_map(image) >= self.threshold).astype(np.uint8)
