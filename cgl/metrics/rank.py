"""Rank correlation (Spearman / Kendall) and leave-one-model-out sensitivity."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def rankdata_average(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=float)
    i = 0
    while i < len(arr):
        j = i
        while j + 1 < len(arr) and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean()
    y = y - y.mean()
    denom = float(np.sqrt((x * x).sum() * (y * y).sum()))
    if denom == 0:
        return 0.0
    return float((x * y).sum() / denom)


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    if a.size != b.size or a.size < 2:
        raise ValueError("Need equal-length sequences of length >= 2")
    return _pearson(rankdata_average(a), rankdata_average(b))


def kendall_tau(x: Sequence[float], y: Sequence[float]) -> float:
    """Kendall tau-b (ties handled)."""
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    n = a.size
    if b.size != n or n < 2:
        raise ValueError("Need equal-length sequences of length >= 2")
    concordant = discordant = tie_a = tie_b = 0
    for i in range(n):
        for j in range(i + 1, n):
            da = a[i] - a[j]
            db = b[i] - b[j]
            if da == 0 and db == 0:
                continue
            if da == 0:
                tie_a += 1
            elif db == 0:
                tie_b += 1
            elif da * db > 0:
                concordant += 1
            else:
                discordant += 1
    denom = np.sqrt((concordant + discordant + tie_a) * (concordant + discordant + tie_b))
    if denom == 0:
        return 0.0
    return float((concordant - discordant) / denom)


def leave_one_model_out_sensitivity(
    models: Sequence[str],
    detection_rank_metric: Sequence[float],
    grading_error: Sequence[float],
) -> dict[str, Any]:
    """RQ1 robustness: full rank correlations plus leave-one-model-out rows."""
    models = list(models)
    x = np.asarray(detection_rank_metric, dtype=float)
    y = np.asarray(grading_error, dtype=float)
    if not (len(models) == len(x) == len(y)):
        raise ValueError("models, detection and grading arrays must have equal length")
    if len(models) < 3:
        raise ValueError("Need at least 3 models for leave-one-out")
    full = {
        "n_models": len(models),
        "spearman": spearman(x, y),
        "kendall": kendall_tau(x, y),
    }
    rows = []
    for i, name in enumerate(models):
        mask = np.ones(len(models), dtype=bool)
        mask[i] = False
        rows.append(
            {
                "dropped_model": name,
                "spearman": spearman(x[mask], y[mask]),
                "kendall": kendall_tau(x[mask], y[mask]),
            }
        )
    return {"full": full, "leave_one_out": rows}
