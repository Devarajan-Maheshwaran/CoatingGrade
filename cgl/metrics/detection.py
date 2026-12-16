"""Detection-space metrics: mIoU, Dice, pixel P/R, FNR@FPR."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def _flatten_binary(*arrays: np.ndarray) -> list[np.ndarray]:
    return [np.asarray(a).astype(bool).ravel() for a in arrays]


def miou(pred: np.ndarray, gt: np.ndarray, num_classes: int = 2) -> float:
    """Mean IoU over classes present in pred or gt (binary foreground if num_classes=2)."""
    p = np.asarray(pred).astype(int).ravel()
    g = np.asarray(gt).astype(int).ravel()
    if p.size != g.size:
        raise ValueError("pred and gt must have the same number of pixels")
    ious: list[float] = []
    for c in range(num_classes):
        p_c = p == c
        g_c = g == c
        union = np.logical_or(p_c, g_c).sum()
        if union == 0:
            continue
        inter = np.logical_and(p_c, g_c).sum()
        ious.append(float(inter) / float(union))
    return float(np.mean(ious)) if ious else 0.0


def dice(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-9) -> float:
    p, g = _flatten_binary(pred, gt)
    tp = np.logical_and(p, g).sum()
    denom = p.sum() + g.sum()
    return float((2.0 * tp + eps) / (denom + eps))


def pixel_precision_recall(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-12) -> tuple[float, float]:
    p, g = _flatten_binary(pred, gt)
    tp = np.logical_and(p, g).sum()
    fp = np.logical_and(p, ~g).sum()
    fn = np.logical_and(~p, g).sum()
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    return precision, recall


def pr_curve(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (thresholds, precision, recall) sweeping unique scores."""
    s = np.asarray(scores, dtype=float).ravel()
    y = np.asarray(labels).astype(bool).ravel()
    if s.size != y.size:
        raise ValueError("scores and labels must have same length")
    if s.size == 0:
        return np.array([]), np.array([]), np.array([])
    thresholds = np.unique(s)[::-1]
    precisions, recalls = [], []
    total_pos = y.sum()
    for t in thresholds:
        pred = s >= t
        tp = np.logical_and(pred, y).sum()
        fp = np.logical_and(pred, ~y).sum()
        precisions.append(float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0)
        recalls.append(float(tp / total_pos) if total_pos > 0 else 0.0)
    return thresholds, np.array(precisions), np.array(recalls)


def fnr_at_fpr(
    scores: np.ndarray,
    labels: np.ndarray,
    target_fprs: Sequence[float] = (0.01, 0.05),
) -> dict[float, float]:
    """Pick the pixel threshold with empirical FPR <= r and report resulting FNR."""
    s = np.asarray(scores, dtype=float).ravel()
    y = np.asarray(labels).astype(bool).ravel()
    if s.size != y.size:
        raise ValueError("scores and labels must have same length")
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    out: dict[float, float] = {}
    thresholds = np.unique(s)[::-1]
    for r in target_fprs:
        r = float(r)
        if n_pos == 0:
            out[r] = 0.0
            continue
        if n_neg == 0:
            out[r] = 0.0
            continue
        best_fnr = 1.0
        for t in thresholds:
            pred = s >= t
            fpr = np.logical_and(pred, ~y).sum() / n_neg
            if fpr <= r + 1e-12:
                fnr = np.logical_and(~pred, y).sum() / n_pos
                best_fnr = min(best_fnr, float(fnr))
        out[r] = best_fnr
    return out


def detection_metrics(pred: np.ndarray, gt: np.ndarray, scores: np.ndarray | None = None) -> dict[str, float]:
    p, r = pixel_precision_recall(pred, gt)
    result = {
        "miou": miou(pred, gt),
        "dice": dice(pred, gt),
        "pixel_precision": p,
        "pixel_recall": r,
    }
    if scores is not None:
        fnrs = fnr_at_fpr(scores, gt, (0.01, 0.05))
        result["fnr_at_fpr_0.01"] = fnrs[0.01]
        result["fnr_at_fpr_0.05"] = fnrs[0.05]
    return result
