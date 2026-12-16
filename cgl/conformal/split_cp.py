"""Split conformal prediction from scratch."""
from __future__ import annotations

import math
from typing import Callable, Iterable, Sequence

import numpy as np


def score(y_true: float, y_pred: float) -> float:
    """Nonconformity score |y_true - y_pred| for regression-style split CP."""
    arr = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    if arr.ndim == 0:
        return float(abs(arr))
    return np.abs(arr)


nonconformity_score = score


def conformal_quantile(scores: Sequence[float], alpha: float) -> float:
    """Quantile with level ceil((n+1)(1-alpha))/n; inf when the level exceeds 1."""
    arr = np.asarray(scores, dtype=float).ravel()
    n = arr.size
    if n == 0:
        raise ValueError("No calibration scores")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    if k <= 0:
        return float("-inf")
    ordered = np.sort(arr)
    return float(ordered[k - 1])


def split_cp(scores_cal: Sequence[float], alpha: float) -> float:
    """Return the score threshold for split conformal prediction."""
    return conformal_quantile(scores_cal, alpha)


def prediction_set(
    candidates: Iterable[int],
    score_fn: Callable[[int], float],
    threshold: float,
) -> set[int]:
    """Return candidate labels whose nonconformity score is <= threshold."""
    return {int(c) for c in candidates if score_fn(int(c)) <= threshold}
