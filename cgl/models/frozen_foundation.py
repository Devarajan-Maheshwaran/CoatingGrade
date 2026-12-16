"""Frozen DINOv2 + linear/UperNet head — the MUST_BEAT baseline.

CPU tiny stub: does not download or run real DINOv2 weights.  It mirrors the
interface and metadata so tests and the harness can run without a GPU.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .base import Segmenter, _threshold_mask, _to_gray


class FrozenFoundationSegmenter(Segmenter):
    must_beat = True

    def __init__(
        self,
        backbone: str = "dinov2_vit_s14",
        head: str = "upernet",
        resolution: int = 512,
        freeze_backbone: bool = True,
    ):
        if backbone not in {"dinov2_vit_s14", "dinov2_vit_b14"}:
            raise ValueError(f"Unsupported backbone: {backbone}")
        if head not in {"linear", "upernet"}:
            raise ValueError(f"Unsupported head: {head}")
        self.backbone_name = backbone
        self.head = head
        self.resolution = resolution
        self.freeze_backbone = freeze_backbone
        self.name = f"frozen_{backbone}_{head}"
        self.tuning_space = {
            "lr": [1e-4, 3e-4, 1e-3],
            "batch_size": [4, 8],
            "schedule": ["cosine", "linear"],
            "head": [head],
        }
        self.tuning_trials = 6
        self.max_epochs = 30
        self.estimated_vram_gb = 6.5 if backbone.endswith("s14") else 9.0

    def predict(self, image: Any) -> np.ndarray:
        gray = _to_gray(image)
        # Deterministic tiny proxy for a trained head; not a severity classifier.
        offset = 0.5 if self.head == "upernet" else 0.8
        return _threshold_mask(gray, offset).astype(np.uint8)
