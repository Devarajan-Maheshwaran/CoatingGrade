"""Inter-rater agreement: Fleiss' kappa, Krippendorff's alpha, pairwise QWK."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .grading import qwk


def _clean_ratings(ratings: Any) -> np.ndarray:
    arr = np.asarray(ratings, dtype=float)
    if arr.ndim != 2:
        raise ValueError("ratings must be 2-D: items x raters")
    return arr


def fleiss_kappa(ratings: Any) -> float:
    """Fleiss' kappa for items x raters with a fixed number of raters per item."""
    arr = _clean_ratings(ratings)
    n_items, n_raters = arr.shape
    if n_items == 0 or n_raters < 2:
        raise ValueError("Need at least 1 item and 2 raters")
    if np.isnan(arr).any():
        raise ValueError("fleiss_kappa requires complete ratings (no NaN)")
    categories = np.unique(arr)
    k = len(categories)
    if k < 2:
        return 1.0
    counts = np.zeros((n_items, k), dtype=float)
    for j, c in enumerate(categories):
        counts[:, j] = (arr == c).sum(axis=1)
    p_i = (np.sum(counts * counts, axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = float(p_i.mean())
    p_j = counts.sum(axis=0) / (n_items * n_raters)
    p_e = float(np.sum(p_j * p_j))
    if abs(1.0 - p_e) < 1e-12:
        return 1.0
    return float((p_bar - p_e) / (1.0 - p_e))


def _pairwise_distances(values_a: np.ndarray, values_b: np.ndarray, metric: str, value_counts: dict[float, int]) -> np.ndarray:
    if metric == "nominal":
        return (values_a != values_b).astype(float)
    # ordinal: cumulative count distance
    ordered = sorted(value_counts)
    ranks = {v: i for i, v in enumerate(ordered)}
    cum = np.cumsum([value_counts[v] for v in ordered])
    total = cum[-1]
    diffs = np.zeros(np.broadcast(values_a, values_b).shape, dtype=float)
    va = np.broadcast_to(values_a, diffs.shape)
    vb = np.broadcast_to(values_b, diffs.shape)
    for i, a in enumerate(ordered):
        for j, b in enumerate(ordered):
            if i == j:
                continue
            lo, hi = (i, j) if i < j else (j, i)
            # sum_{g=lo}^{hi} n_g minus half of endpoints
            seg = cum[hi] - (cum[lo - 1] if lo > 0 else 0.0)
            d = seg - 0.5 * (value_counts[ordered[lo]] + value_counts[ordered[hi]])
            d = d / total
            mask = None
            diffs = np.where((va == a) & (vb == b), d * d, diffs)
    return diffs


def krippendorff_alpha(ratings: Any, level: str = "ordinal") -> float:
    """Krippendorff's alpha with missing values (NaN) allowed; levels: nominal, ordinal."""
    if level not in {"nominal", "ordinal"}:
        raise ValueError(f"Unsupported level: {level}")
    arr = _clean_ratings(ratings)
    n_items, n_raters = arr.shape
    if n_raters < 2:
        raise ValueError("Need at least 2 raters")
    all_vals = arr[~np.isnan(arr)]
    if all_vals.size == 0:
        raise ValueError("No ratings")
    values, counts = np.unique(all_vals, return_counts=True)
    value_counts = {float(v): int(c) for v, c in zip(values, counts)}

    # observed disagreement
    do_num = 0.0
    do_den = 0.0
    for row in arr:
        valid = row[~np.isnan(row)]
        m = valid.size
        if m < 2:
            continue
        va = valid[:, None]
        vb = valid[None, :]
        d = _pairwise_distances(va, vb, level, value_counts)
        do_num += float(np.sum(d)) / (m - 1)
        do_den += m
    if do_den == 0:
        return 1.0
    d_o = do_num / do_den

    # expected disagreement over all value pairs
    n_total = int(all_vals.size)
    once = np.ones(n_total)
    va = all_vals[:, None]
    vb = all_vals[None, :]
    d_e = float(np.sum(_pairwise_distances(va, vb, level, value_counts))) / (n_total * (n_total - 1))
    if d_e == 0:
        return 1.0
    return float(1.0 - d_o / d_e)


def pairwise_qwk(ratings: Any) -> dict[tuple[int, int], float]:
    """Pairwise quadratic weighted kappa for all rater pairs (complete pairs only)."""
    arr = _clean_ratings(ratings)
    n_items, n_raters = arr.shape
    out: dict[tuple[int, int], float] = {}
    for i in range(n_raters):
        for j in range(i + 1, n_raters):
            mask = ~np.isnan(arr[:, i]) & ~np.isnan(arr[:, j])
            if mask.sum() == 0:
                continue
            out[(i, j)] = qwk(arr[mask, i].astype(int), arr[mask, j].astype(int))
    return out


def agreement_summary(ratings: Any) -> dict[str, Any]:
    arr = _clean_ratings(ratings)
    # Fleiss needs complete data; pairwise QWK handles NaN.
    complete = arr[~np.isnan(arr).any(axis=1)]
    result: dict[str, Any] = {
        "krippendorff_alpha": krippendorff_alpha(arr),
        "pairwise_qwk": {f"{i}-{j}": v for (i, j), v in pairwise_qwk(arr).items()},
    }
    if len(complete) > 0:
        result["fleiss_kappa"] = fleiss_kappa(complete)
    else:
        result["fleiss_kappa"] = None
    return result
