"""YOLOv8-seg reimplementation stub (published SOTA baseline, Track A)."""
from __future__ import annotations

from typing import Any

import numpy as np

from .base import Segmenter, _threshold_mask, _to_gray


class YOLOSegSegmenter(Segmenter):
    must_beat = False

    def __init__(self, variant: str = "yolov8s-seg", resolution: int = 512):
        if variant not in {"yolov8s-seg", "yolov8m-seg"}:
            raise ValueError(f"Unsupported YOLOv8-seg variant: {variant}")
        self.variant = variant
        self.backbone_name = variant
        self.resolution = resolution
        self.name = variant
        self.tuning_space = {
            "lr": [1e-3, 3e-3, 1e-2],
            "batch_size": [8, 16],
            "schedule": ["cosine", "linear"],
        }
        self.tuning_trials = 6
        self.max_epochs = 30
        self.estimated_vram_gb = 5.0 if variant.startswith("yolov8s") else 7.5

    def predict(self, image: Any) -> np.ndarray:
        gray = _to_gray(image)
        return _threshold_mask(gray, 0.7).astype(np.uint8)
