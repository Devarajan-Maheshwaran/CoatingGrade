"""Mask-first segmentation baselines (CPU tiny stubs for tests)."""
from __future__ import annotations

from typing import Any

from .amp import amp_parity_check, fp16_round
from .base import Distribution, Mask, Segmenter
from .deeplab import DeepLabSegmenter, DeepLabV3PlusSegmenter
from .feature_cache import FeatureCache, precompute_frozen_features
from .frozen_foundation import (
    FrozenDINOv2LinearSegmenter,
    FrozenDINOv2Segmenter,
    FrozenDINOv2UperNetSegmenter,
    FrozenFoundationSegmenter,
)
from .patchcore import PatchCoreSegmenter
from .resolution import (
    FIXED_CROP_RESOLUTION,
    ResolutionProtocolError,
    assert_no_test_time_shrinking,
    assert_resolution_equal,
    resolution_record,
    scan_for_test_time_shrinking,
)
from .tuner import BudgetMismatchError, EqualBudgetTuner, TrialResult, enforce_equal_budget
from .yoloseg import YOLOSegSegmenter, YOLOv8SegSegmenter

_MODEL_NAMES: dict[str, tuple[type[Segmenter], dict[str, Any]]] = {
    "frozen_dinov2_vit_s14_linear": (
        FrozenFoundationSegmenter,
        {"backbone": "dinov2_vit_s14", "head": "linear"},
    ),
    "frozen_dinov2_vit_s14_upernet": (
        FrozenFoundationSegmenter,
        {"backbone": "dinov2_vit_s14", "head": "upernet"},
    ),
    "frozen_dinov2_vit_b14_linear": (
        FrozenFoundationSegmenter,
        {"backbone": "dinov2_vit_b14", "head": "linear"},
    ),
    "frozen_dinov2_vit_b14_upernet": (
        FrozenFoundationSegmenter,
        {"backbone": "dinov2_vit_b14", "head": "upernet"},
    ),
    "yolov8s-seg": (YOLOSegSegmenter, {"variant": "yolov8s-seg"}),
    "yolov8m-seg": (YOLOSegSegmenter, {"variant": "yolov8m-seg"}),
    "deeplabv3plus_resnet50": (DeepLabSegmenter, {"backbone": "resnet50"}),
    "patchcore_wide_resnet50_2": (PatchCoreSegmenter, {"backbone": "wide_resnet50_2"}),
}

MODEL_REGISTRY = tuple(sorted(_MODEL_NAMES))


def build_model(name: str, *, resolution: int = 512, **kwargs: Any) -> Segmenter:
    """Construct a Segmenter by config model name."""
    if name not in _MODEL_NAMES:
        raise KeyError(f"Unknown model {name!r}. Known: {sorted(_MODEL_NAMES)}")
    cls, defaults = _MODEL_NAMES[name]
    params = dict(defaults)
    params.update(kwargs)
    res = int(params.pop("resolution", resolution))
    return cls(resolution=res, **params)


get_model = build_model


def list_models() -> list[str]:
    return list(MODEL_REGISTRY)


__all__ = [
    "Mask",
    "Distribution",
    "Segmenter",
    "FrozenFoundationSegmenter",
    "FrozenDINOv2LinearSegmenter",
    "FrozenDINOv2UperNetSegmenter",
    "FrozenDINOv2Segmenter",
    "YOLOSegSegmenter",
    "YOLOv8SegSegmenter",
    "DeepLabSegmenter",
    "DeepLabV3PlusSegmenter",
    "PatchCoreSegmenter",
    "FeatureCache",
    "precompute_frozen_features",
    "EqualBudgetTuner",
    "TrialResult",
    "BudgetMismatchError",
    "enforce_equal_budget",
    "FIXED_CROP_RESOLUTION",
    "ResolutionProtocolError",
    "assert_resolution_equal",
    "resolution_record",
    "scan_for_test_time_shrinking",
    "assert_no_test_time_shrinking",
    "amp_parity_check",
    "fp16_round",
    "MODEL_REGISTRY",
    "build_model",
    "get_model",
    "list_models",
]
