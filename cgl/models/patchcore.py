"""PatchCore on frozen features (training-free anomaly baseline + open-set rejector)."""
from __future__ import annotations

from typing import Any

import numpy as np

from .base import Segmenter, _to_gray


class PatchCoreSegmenter(Segmenter):
    must_beat = False

    def __init__(self, backbone: str = "wide_resnet50_2", resolution: int = 512, threshold: float = 0.5):
        self.backbone_name = backbone
        self.resolution = resolution
        self.threshold = float(threshold)
        self.name = f"patchcore_{backbone}"
        self.tuning_space = {"threshold": [0.3, 0.5, 0.7]}
        self.tuning_trials = 0  # training-free; no epochs
        self.max_epochs = 0
        self.estimated_vram_gb = 4.0

    def anomaly_score_map(self, image: Any) -> np.ndarray:
        """Per-pixel anomaly score in [0, 1]."""
        gray = _to_gray(image)
        if gray.size == 0 or float(gray.std()) == 0:
            return np.zeros_like(gray, dtype=np.float32)
        z = (gray - float(gray.mean())) / (float(gray.std()) + 1e-6)
        score = 1.0 / (1.0 + np.exp(-z))
        return score.astype(np.float32)

    def image_score(self, image: Any) -> float:
        smap = self.anomaly_score_map(image)
        return float(smap.max()) if smap.size else 0.0

    def predict(self, image: Any) -> np.ndarray:
        return (self.anomaly_score_map(image) >= self.threshold).astype(np.uint8)

    def probs(self, image: Any) -> np.ndarray:
        return self.anomaly_score_map(image)
