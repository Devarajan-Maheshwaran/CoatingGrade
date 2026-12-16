"""Grading-space metrics: MAE, QWK, within-1, under-grading, severe miss, boundary split."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from cgl.grade.mapper import is_boundary_adjacent


def _arrays(y_true: Sequence[int], y_pred: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if yt.size == 0:
        raise ValueError("empty arrays")
    return yt, yp


def mae(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    yt, yp = _arrays(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp)))


def qwk(y_true: Sequence[int], y_pred: Sequence[int], labels: Sequence[int] | None = None) -> float:
    """Quadratic weighted kappa, w_ij = (i-j)^2 / (K-1)^2 over integer labels."""
    yt = np.asarray(y_true, dtype=int).ravel()
    yp = np.asarray(y_pred, dtype=int).ravel()
    if yt.size != yp.size:
        raise ValueError("y_true and y_pred must have the same length")
    if yt.size == 0:
        raise ValueError("empty arrays")
    if labels is None:
        uniq = sorted(set(yt.tolist()) | set(yp.tolist()))
    else:
        uniq = sorted(int(x) for x in labels)
    if len(uniq) < 2:
        return 1.0
    index = {v: i for i, v in enumerate(uniq)}
    k = len(uniq)
    obs = np.zeros((k, k), dtype=float)
    for a, b in zip(yt, yp):
        obs[index[int(a)], index[int(b)]] += 1.0
    n = obs.sum()
    hist_t = obs.sum(axis=1)
    hist_p = obs.sum(axis=0)
    expected = np.outer(hist_t, hist_p) / n
    weights = np.zeros((k, k), dtype=float)
    for i in range(k):
        for j in range(k):
            weights[i, j] = ((i - j) ** 2) / ((k - 1) ** 2)
    denom = float(np.sum(weights * expected))
    if denom == 0.0:
        return 1.0
    num = float(np.sum(weights * obs))
    return float(1.0 - num / denom)


def within_one(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    yt, yp = _arrays(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp) <= 1.0))


def under_grading_rate(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """P(yhat < y) — predicted grade lower than true (less severe)."""
    yt, yp = _arrays(y_true, y_pred)
    return float(np.mean(yp < yt))


def severe_miss_rate(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """P(y - yhat >= 2)."""
    yt, yp = _arrays(y_true, y_pred)
    return float(np.mean((yt - yp) >= 2.0))


def ece(confidences: Sequence[float], correct: Sequence[bool], n_bins: int = 10) -> float:
    conf = np.asarray(confidences, dtype=float).ravel()
    corr = np.asarray(correct, dtype=float).ravel()
    if conf.size == 0 or conf.size != corr.size:
        raise ValueError("confidences and correct must be non-empty and same length")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total = conf.size
    value = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if mask.any():
            value += (mask.sum() / total) * abs(corr[mask].mean() - conf[mask].mean())
    return float(value)


def grading_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, float]:
    return {
        "mae": mae(y_true, y_pred),
        "qwk": qwk(y_true, y_pred),
        "within_1": within_one(y_true, y_pred),
        "under_grading_rate": under_grading_rate(y_true, y_pred),
        "severe_miss_rate": severe_miss_rate(y_true, y_pred),
    }


def boundary_split(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    boundary_flags: Sequence[bool],
) -> dict[str, Any]:
    """Report grade MAE excluding vs including threshold-adjacent samples (FR-G-5)."""
    yt, yp = _arrays(y_true, y_pred)
    flags = np.asarray(boundary_flags, dtype=bool)
    if flags.shape != yt.shape:
        raise ValueError("boundary_flags must match y_true shape")
    def _safe(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.mean(np.abs(a - b))) if a.size else float("nan")
    non_boundary = ~flags
    including = {
        "n": int(yt.size),
        "mae": _safe(yt, yp),
        "within_1": float(np.mean(np.abs(yt - yp) <= 1.0)),
        "qwk": qwk(yt.astype(int), yp.astype(int)),
    }
    excluding = {
        "n": int(non_boundary.sum()),
        "mae": _safe(yt[non_boundary], yp[non_boundary]),
        "within_1": float(np.mean(np.abs(yt[non_boundary] - yp[non_boundary]) <= 1.0))
        if non_boundary.any()
        else float("nan"),
        "qwk": qwk(yt[non_boundary].astype(int), yp[non_boundary].astype(int))
        if non_boundary.any()
        else float("nan"),
    }
    boundary_only = {
        "n": int(flags.sum()),
        "mae": _safe(yt[flags], yp[flags]),
        "within_1": float(np.mean(np.abs(yt[flags] - yp[flags]) <= 1.0))
        if flags.any()
        else float("nan"),
        "qwk": qwk(yt[flags].astype(int), yp[flags].astype(int))
        if flags.any()
        else float("nan"),
    }
    return {
        "all": including,
        "including_boundary": including,
        "excluding_boundary": excluding,
        "boundary_only": boundary_only,
        "boundary_fraction": float(flags.mean()),
    }


def boundary_adjacent_flags(
    areas_pct: Sequence[float],
    *,
    thresholds: tuple[float, ...] | None = None,
    relative_tolerance: float = 0.20,
) -> list[bool]:
    """Classify area-% samples as threshold-adjacent (default +/-20 % band)."""
    kwargs: dict[str, Any] = {"relative_tolerance": relative_tolerance}
    if thresholds is not None:
        kwargs["thresholds"] = tuple(float(t) for t in thresholds)
    return [bool(is_boundary_adjacent(float(a), **kwargs)) for a in areas_pct]


def boundary_adjacent_split(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    areas_pct: Sequence[float],
    *,
    thresholds: tuple[float, ...] | None = None,
    relative_tolerance: float = 0.20,
) -> dict[str, Any]:
    """Boundary-adjacent split computed directly from area percentages."""
    flags = boundary_adjacent_flags(
        areas_pct, thresholds=thresholds, relative_tolerance=relative_tolerance
    )
    return boundary_split(y_true, y_pred, flags)
