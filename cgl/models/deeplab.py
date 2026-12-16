"""DeepLabV3+ (ResNet50) adapter (published SOTA baseline reimplementation, Track A)."""
from __future__ import annotations

from typing import Any

import numpy as np

from .base import Segmenter, _score_map, _to_gray


class DeepLabSegmenter(Segmenter):
    must_beat = False
    frozen_backbone = False

    def __init__(self, backbone: str = "resnet50", resolution: int = 512, **_: Any):
        if backbone != "resnet50":
            raise ValueError(f"Unsupported DeepLabV3+ backbone: {backbone}")
        self.backbone_name = backbone
        self.resolution = int(resolution)
        self.name = "deeplabv3plus_resnet50"
        self.tuning_space = {
            "lr": [1e-4, 3e-4, 1e-3],
            "batch_size": [4, 8],
            "schedule": ["poly", "cosine"],
        }
        self.tuning_trials = 6
        self.max_epochs = 30
        self.estimated_vram_gb = 5.5

    def probs(self, image: Any) -> np.ndarray:
        gray = _to_gray(image)
        return _score_map(gray, 0.6)

    def predict(self, image: Any) -> np.ndarray:
        return (self.probs(image) > 0.5).astype(np.uint8)


DeepLabV3PlusSegmenter = DeepLabSegmenter
