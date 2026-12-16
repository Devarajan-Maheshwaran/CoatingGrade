"""Recompute metrics from persisted per-sample predictions (no re-inference)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from cgl.conformal.crc import indicator_weight_losses
from cgl.metrics.detection import dice, miou, pixel_precision_recall
from cgl.metrics.grading import boundary_split, grading_metrics


def parse_predictions_jsonl(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def load_predictions_file(path: str | Path) -> list[dict[str, Any]]:
    return parse_predictions_jsonl(Path(path).read_text(encoding="utf-8"))


def load_predictions_from_store(store: Any, run_id: str) -> list[dict[str, Any]]:
    rel = f"runs/{run_id}/predictions.jsonl"
    return parse_predictions_jsonl(store.get_bytes(rel).decode("utf-8"))


def recompute_metrics_from_predictions(
    predictions: Sequence[dict[str, Any]],
    *,
    alpha: float = 0.05,
    beta: float = 1.0,
    thresholds: tuple[float, ...] | None = None,
    relative_tolerance: float = 0.20,
) -> dict[str, Any]:
    """Recompute detection, grading, boundary and conformal metrics from rows."""
    preds = list(predictions)
    if not preds:
        raise ValueError("No predictions to recompute from")
    y_true = [int(p["y_true"]) for p in preds]
    y_pred = [int(p["y_pred"]) for p in preds]

    # Detection: use per-pixel masks when persisted (exact recomputation).
    true_masks = [p.get("true_mask") for p in preds]
    pred_masks = [p.get("pred_mask") for p in preds]
    detection: dict[str, Any] | None = None
    if all(m is not None for m in true_masks) and all(m is not None for m in pred_masks):
        tm = np.concatenate([np.asarray(m, dtype=np.uint8).ravel() for m in true_masks])
        pm = np.concatenate([np.asarray(m, dtype=np.uint8).ravel() for m in pred_masks])
        precision, recall = pixel_precision_recall(pm, tm)
        detection = {
            "miou": miou(pm, tm),
            "dice": dice(pm, tm),
            "pixel_precision": precision,
            "pixel_recall": recall,
        }
        if all(p.get("pixel_scores") is not None for p in preds):
            from cgl.metrics.detection import fnr_at_fpr

            scores = np.concatenate(
                [np.asarray(p["pixel_scores"], dtype=float).ravel() for p in preds]
            )
            fnrs = fnr_at_fpr(scores, tm, (0.01, 0.05))
            detection["fnr_at_fpr_0.01"] = fnrs[0.01]
            detection["fnr_at_fpr_0.05"] = fnrs[0.05]
    elif any(p.get("detection") for p in preds):
        # Fallback if only per-sample detection values were persisted.
        per_det = [p["detection"] for p in preds if p.get("detection")]
        detection = {
            k: float(np.mean([d[k] for d in per_det if k in d]))
            for k in ("miou", "dice", "pixel_precision", "pixel_recall")
            if any(k in d for d in per_det)
        }

    grading = grading_metrics(y_true, y_pred)
    flags: list[bool] = []
    if all("boundary_flagged" in p for p in preds):
        flags = [bool(p["boundary_flagged"]) for p in preds]
    elif all("area_true_pct" in p for p in preds):
        from cgl.metrics.grading import boundary_adjacent_flags

        flags = boundary_adjacent_flags(
            [float(p["area_true_pct"]) for p in preds],
            thresholds=thresholds,
            relative_tolerance=relative_tolerance,
        )
    grading_boundary = boundary_split(y_true, y_pred, flags) if flags else None

    conformal: dict[str, Any] | None = None
    if all("lower" in p and "upper" in p for p in preds):
        lowers = np.asarray([int(p["lower"]) for p in preds], dtype=float)
        uppers = np.asarray([int(p["upper"]) for p in preds], dtype=float)
        losses = indicator_weight_losses(
            np.asarray(y_true, dtype=float), lowers, uppers, float(beta)
        )
        coverage = float(
            np.mean([l <= y <= u for y, l, u in zip(y_true, lowers, uppers)])
        )
        conformal = {
            "alpha": float(alpha),
            "beta": float(beta),
            "empirical_risk": float(losses.mean()),
            "coverage": coverage,
        }
    result: dict[str, Any] = {
        "n_samples": len(preds),
        "y_true": y_true,
        "y_pred": y_pred,
        "grading": grading,
        "grading_boundary_split": grading_boundary,
        "conformal": conformal,
    }
    if detection is not None:
        result["detection"] = detection
    if all("group_id" in p for p in preds):
        result["n_test_groups"] = len({str(p["group_id"]) for p in preds})
    return result


def recompute_run_metrics(
    store: Any,
    run_id: str,
    *,
    alpha: float | None = None,
    beta: float = 1.0,
) -> dict[str, Any]:
    """Load persisted predictions for a run and recompute metrics without model inference."""
    preds = load_predictions_from_store(store, run_id)
    calib: dict[str, Any] = {}
    if store.exists(f"runs/{run_id}/calibration.json"):
        calib = store.get_json(f"runs/{run_id}/calibration.json")
    a = float(alpha if alpha is not None else calib.get("alpha", 0.05))
    b = float(calib.get("beta", beta))
    return recompute_metrics_from_predictions(preds, alpha=a, beta=b)


__all__ = [
    "parse_predictions_jsonl",
    "load_predictions_file",
    "load_predictions_from_store",
    "recompute_metrics_from_predictions",
    "recompute_run_metrics",
]
