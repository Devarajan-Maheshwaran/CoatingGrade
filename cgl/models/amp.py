"""AMP FP16 vs FP32 parity measurement (NFR-A-4).

The stubs use numpy.  FP16 is simulated by rounding probability maps to
float16 and back to float32.  When torch is installed the same helper can be
called with torch probability tensors, but the CPU path needs no GPU.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable

import numpy as np

from cgl.metrics.detection import dice, miou

DEFAULT_PROB_TOL = 1e-3
DEFAULT_METRIC_TOL = 1e-3


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def fp16_round(array: Any) -> np.ndarray:
    """Round an array through float16 and return float32."""
    arr = _to_numpy(array).astype(np.float16)
    return arr.astype(np.float32)


def amp_parity_check(
    model: Any,
    images: Iterable[Any],
    *,
    threshold: float = 0.5,
    metric_fns: dict[str, Callable[[np.ndarray, np.ndarray], float]] | None = None,
    prob_tol: float = DEFAULT_PROB_TOL,
    metric_tol: float = DEFAULT_METRIC_TOL,
) -> dict[str, Any]:
    """Measure FP16-vs-FP32 max probability difference and metric delta."""
    images = list(images)
    if not images:
        raise ValueError("amp_parity_check requires at least one image")

    probs32 = [np.asarray(model.probs(im), dtype=np.float32) for im in images]
    probs16 = [fp16_round(p) for p in probs32]

    diffs = [np.abs(a - b) for a, b in zip(probs32, probs16)]
    max_prob_diff = float(max(float(d.max()) if d.size else 0.0 for d in diffs))
    mean_prob_diff = float(np.mean([float(d.mean()) if d.size else 0.0 for d in diffs]))

    masks32 = [(p >= threshold).astype(np.uint8) for p in probs32]
    masks16 = [(p >= threshold).astype(np.uint8) for p in probs16]
    flat32 = np.concatenate([m.ravel() for m in masks32])
    flat16 = np.concatenate([m.ravel() for m in masks16])
    flip_fraction = float(np.mean(flat32 != flat16)) if flat32.size else 0.0

    metrics = metric_fns or {"dice": dice, "miou": miou}
    metric_delta_detail: dict[str, float] = {}
    for name, fn in metrics.items():
        try:
            value_fp32 = float(fn(flat32, flat32))
            value_fp16 = float(fn(flat16, flat32))
            delta = abs(value_fp32 - value_fp16)
        except Exception:
            delta = flip_fraction
        metric_delta_detail[name] = delta
    metric_delta = float(max(metric_delta_detail.values())) if metric_delta_detail else flip_fraction

    passed = bool(max_prob_diff <= prob_tol and metric_delta <= metric_tol)
    return {
        "fp32_dtype": "float32",
        "fp16_dtype": "float16",
        "simulated_fp16": True,
        "n_images": len(images),
        "max_prob_diff": max_prob_diff,
        "max_abs_prob_diff": max_prob_diff,
        "mean_prob_diff": mean_prob_diff,
        "metric_delta": metric_delta,
        "metric_delta_detail": metric_delta_detail,
        "mask_flip_fraction": flip_fraction,
        "prob_tol": float(prob_tol),
        "metric_tol": float(metric_tol),
        "passed": passed,
    }
