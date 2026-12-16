"""Rank correlation (Spearman / Kendall), bootstrap CI and RQ1 analysis."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np


class BareRankResultError(ValueError):
    """Raised when a rank correlation is reported without its bootstrap CI."""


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


def _percentile_ci(samples: Sequence[float], alpha: float) -> tuple[float, float]:
    arr = np.asarray(samples, dtype=float)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    low = float(np.percentile(arr, 100.0 * alpha / 2.0))
    high = float(np.percentile(arr, 100.0 * (1.0 - alpha / 2.0)))
    return low, high


def bootstrap_rank_ci(
    x: Sequence[float],
    y: Sequence[float],
    *,
    B: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired bootstrap CI for Spearman rho and Kendall tau across models."""
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    if a.size != b.size or a.size < 2:
        raise ValueError("Need equal-length sequences of length >= 2")
    point_s = spearman(a, b)
    point_k = kendall_tau(a, b)
    rng = np.random.default_rng(int(seed))
    n = int(a.size)
    s_samples = np.zeros(int(B), dtype=float)
    k_samples = np.zeros(int(B), dtype=float)
    for idx in range(int(B)):
        draw = rng.integers(0, n, size=n)
        s_samples[idx] = spearman(a[draw], b[draw])
        k_samples[idx] = kendall_tau(a[draw], b[draw])
    s_low, s_high = _percentile_ci(s_samples, alpha)
    k_low, k_high = _percentile_ci(k_samples, alpha)
    return {
        "spearman": point_s,
        "kendall": point_k,
        "spearman_ci": {
            "estimate": point_s,
            "low": s_low,
            "high": s_high,
            "alpha": float(alpha),
            "B": int(B),
            "seed": int(seed),
            "method": "paired_model_bootstrap",
            "percentiles": [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)],
        },
        "kendall_ci": {
            "estimate": point_k,
            "low": k_low,
            "high": k_high,
            "alpha": float(alpha),
            "B": int(B),
            "seed": int(seed),
            "method": "paired_model_bootstrap",
            "percentiles": [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)],
        },
        "bootstrap_ci": [s_low, s_high],
        "B": int(B),
        "seed": int(seed),
        "alpha": float(alpha),
    }


def group_bootstrap_rank_ci(
    grouped_by_model: dict[str, Sequence[dict[str, Any]]],
    *,
    detection_key: str = "miou",
    grading_key: str = "mae",
    B: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
    group_key: str = "group_id",
) -> dict[str, Any]:
    """RQ1 group bootstrap: resample groups, recompute each model metric, then rho.

    ``grouped_by_model`` maps model name -> per-sample dicts. Each sample dict
    must have ``group_key`` and either top-level or nested
    ``detection``/``grading`` metric values.
    """
    models = sorted(grouped_by_model)
    if len(models) < 2:
        raise ValueError("Need at least 2 models for rank correlation")
    group_sets = []
    per_group: dict[str, dict[str, tuple[float, float]]] = {}
    for model in models:
        records = list(grouped_by_model[model])
        buckets: dict[str, list[tuple[float, float]]] = {}
        for rec in records:
            gid = str(rec[group_key])
            det = rec.get("detection", rec)
            grad = rec.get("grading", rec)
            dv = det.get(detection_key, rec.get(detection_key))
            gv = grad.get(grading_key, rec.get(grading_key))
            if dv is None or gv is None:
                continue
            buckets.setdefault(gid, []).append((float(dv), float(gv)))
        if not buckets:
            raise ValueError(f"No usable per-group records for model {model!r}")
        group_sets.append(set(buckets))
        per_group[model] = {
            gid: (float(np.mean([v[0] for v in vals])), float(np.mean([v[1] for v in vals])))
            for gid, vals in buckets.items()
        }
    common_groups = sorted(set.intersection(*group_sets)) if group_sets else []
    if len(common_groups) == 0:
        raise ValueError("Models share no common groups for group bootstrap")

    def _model_metric_arrays(group_ids: Sequence[str]) -> tuple[list[float], list[float]]:
        det_vals: list[float] = []
        grad_vals: list[float] = []
        for model in models:
            d = [per_group[model][g][0] for g in group_ids]
            e = [per_group[model][g][1] for g in group_ids]
            det_vals.append(float(np.mean(d)))
            grad_vals.append(float(np.mean(e)))
        return det_vals, grad_vals

    point_det, point_grad = _model_metric_arrays(common_groups)
    point_s = spearman(point_det, point_grad)
    point_k = kendall_tau(point_det, point_grad)
    rng = np.random.default_rng(int(seed))
    n_groups = len(common_groups)
    s_samples = np.zeros(int(B), dtype=float)
    k_samples = np.zeros(int(B), dtype=float)
    for b in range(int(B)):
        draw_idx = rng.integers(0, n_groups, size=n_groups)
        draw_groups = [common_groups[int(i)] for i in draw_idx]
        # Use multiplicity-weighted group means efficiently.
        counts: dict[str, int] = {}
        for g in draw_groups:
            counts[g] = counts.get(g, 0) + 1
        det_vals: list[float] = []
        grad_vals: list[float] = []
        for model in models:
            det_vals.append(
                float(
                    sum(per_group[model][g][0] * c for g, c in counts.items()) / n_groups
                )
            )
            grad_vals.append(
                float(
                    sum(per_group[model][g][1] * c for g, c in counts.items()) / n_groups
                )
            )
        s_samples[b] = spearman(det_vals, grad_vals)
        k_samples[b] = kendall_tau(det_vals, grad_vals)
    s_low, s_high = _percentile_ci(s_samples, alpha)
    k_low, k_high = _percentile_ci(k_samples, alpha)
    return {
        "models": models,
        "detection": point_det,
        "grading_error": point_grad,
        "spearman": point_s,
        "kendall": point_k,
        "spearman_ci": {
            "estimate": point_s,
            "low": s_low,
            "high": s_high,
            "alpha": float(alpha),
            "B": int(B),
            "seed": int(seed),
            "method": "group_bootstrap",
            "n_groups": n_groups,
            "percentiles": [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)],
        },
        "kendall_ci": {
            "estimate": point_k,
            "low": k_low,
            "high": k_high,
            "alpha": float(alpha),
            "B": int(B),
            "seed": int(seed),
            "method": "group_bootstrap",
            "n_groups": n_groups,
            "percentiles": [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)],
        },
        "bootstrap_ci": [s_low, s_high],
        "B": int(B),
        "seed": int(seed),
        "alpha": float(alpha),
    }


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
                "n_models": int(mask.sum()),
                "spearman": spearman(x[mask], y[mask]),
                "kendall": kendall_tau(x[mask], y[mask]),
                "delta_spearman": spearman(x[mask], y[mask]) - full["spearman"],
            }
        )
    return {"full": full, "leave_one_model_out": rows}


def rq1_analysis(
    models: Sequence[str],
    detection_metric: Sequence[float],
    grading_error: Sequence[float],
    *,
    detection_name: str = "miou",
    grading_name: str = "mae",
    B: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
    grouped_by_model: dict[str, Sequence[dict[str, Any]]] | None = None,
    group_key: str = "group_id",
) -> dict[str, Any]:
    """RQ1: detection-metric rank vs grading-error rank with bootstrap CI and LOO.

    The result always includes Spearman and Kendall bootstrap intervals and a
    leave-one-model-out sensitivity table (when >= 3 models are present).
    """
    models = [str(m) for m in models]
    x = np.asarray(detection_metric, dtype=float)
    y = np.asarray(grading_error, dtype=float)
    if not (len(models) == len(x) == len(y)):
        raise ValueError("models, detection and grading arrays must have equal length")
    if len(models) < 2:
        raise ValueError("RQ1 needs at least 2 models")
    if grouped_by_model is not None:
        boot = group_bootstrap_rank_ci(
            grouped_by_model,
            detection_key=detection_name,
            grading_key=grading_name,
            B=B,
            seed=seed,
            alpha=alpha,
            group_key=group_key,
        )
        # Keep caller-supplied model order for display while boot keeps sorted.
        point_models = models
    else:
        boot = bootstrap_rank_ci(x, y, B=B, seed=seed, alpha=alpha)
        point_models = models
    result: dict[str, Any] = {
        "research_question": "RQ1",
        "detection_metric": detection_name,
        "grading_metric": grading_name,
        "models": point_models,
        "detection_values": [float(v) for v in x],
        "grading_error_values": [float(v) for v in y],
        "n_models": len(models),
        "spearman": float(boot["spearman"]),
        "kendall": float(boot["kendall"]),
        "spearman_ci": boot["spearman_ci"],
        "kendall_ci": boot["kendall_ci"],
        "bootstrap_ci": boot["bootstrap_ci"],
        "B": int(B),
        "seed": int(seed),
        "alpha": float(alpha),
        "leave_one_model_out": [],
    }
    if len(models) >= 3:
        loo = leave_one_model_out_sensitivity(models, x, y)
        result["leave_one_model_out"] = loo["leave_one_model_out"]
        result["leave_one_model_out_full"] = loo["full"]
    return result


def assert_rq1_result_complete(result: dict[str, Any]) -> None:
    """Refuse a bare rho: CI for both rank metrics and LOO metadata are required."""
    if not isinstance(result, dict):
        raise BareRankResultError("RQ1 result must be a mapping with bootstrap CI")
    if "spearman" not in result:
        raise BareRankResultError("RQ1 result is missing Spearman rho")
    if "spearman_ci" not in result or not isinstance(result["spearman_ci"], dict):
        raise BareRankResultError(
            "Refusing to report a bare Spearman rho without a bootstrap CI"
        )
    ci = result["spearman_ci"]
    for key in ("low", "high", "B", "method"):
        if key not in ci:
            raise BareRankResultError(f"Spearman bootstrap CI is missing {key!r}")
    if int(ci["B"]) <= 0:
        raise BareRankResultError("Bootstrap B must be positive")
    if "kendall" not in result or "kendall_ci" not in result:
        raise BareRankResultError("RQ1 result must include Kendall tau with its CI")
    if "leave_one_model_out" not in result:
        raise BareRankResultError("RQ1 result must include leave-one-model-out sensitivity")


def format_rq1_result(result: dict[str, Any]) -> str:
    """Return a printable RQ1 summary; raises on a bare rho."""
    assert_rq1_result_complete(result)
    s_ci = result["spearman_ci"]
    k_ci = result["kendall_ci"]
    text = (
        f"RQ1 ({result.get('detection_metric', 'miou')} vs "
        f"{result.get('grading_metric', 'mae')}): "
        f"Spearman rho={result['spearman']:.3f} "
        f"[{s_ci['low']:.3f}, {s_ci['high']:.3f}] (B={s_ci['B']}, {s_ci['method']}); "
        f"Kendall tau={result['kendall']:.3f} "
        f"[{k_ci['low']:.3f}, {k_ci['high']:.3f}]; "
        f"n_models={result.get('n_models', len(result.get('models', [])))}; "
        f"LOO rows={len(result.get('leave_one_model_out', []))}"
    )
    return text


format_rank_result = format_rq1_result
rq1_summary = format_rq1_result


def seeded_null_experiment(
    n_models: int = 12,
    seed: int = 0,
    *,
    B: int = 2000,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Seeded null experiment: models of identical quality, no true relationship.

    Detection quality and grading error are generated from the same null quality
    plus independent seeded noise. A valid metric pipeline should show rho near 0.
    """
    n = max(6, int(n_models))
    rng = np.random.default_rng(int(seed))
    quality = np.full(n, 0.5, dtype=float)  # identical underlying quality
    # Two independent measurement-noise rank orderings around the same
    # identical true quality. Search deterministic seeded permutations for one
    # whose centered rank covariance is near zero (the null relationship).
    base = rankdata_average(np.arange(n, dtype=float))
    base_c = base - base.mean()
    best_perm: np.ndarray | None = None
    best_cov = float("inf")
    for _ in range(5000):
        perm = rng.permutation(n)
        cov = float(np.dot(base_c, rankdata_average(perm) - rankdata_average(perm).mean()))
        if abs(cov) < abs(best_cov):
            best_cov = cov
            best_perm = perm.copy()
        if abs(cov) <= 1e-12:
            break
    assert best_perm is not None
    detection = quality + (rankdata_average(np.arange(n, dtype=float)) - base.mean()) / max(1, n)
    # Detection increases with index; grading uses the orthogonal null ordering.
    grading_rank = rankdata_average(best_perm)
    grading_rank = (grading_rank - grading_rank.mean()) / max(1, n)
    grading = quality + grading_rank
    models = [f"null_model_{i:02d}" for i in range(n)]
    result = rq1_analysis(
        models,
        detection.tolist(),
        grading.tolist(),
        detection_name="miou",
        grading_name="mae",
        B=B,
        seed=seed,
        alpha=alpha,
    )
    result["null_experiment"] = True
    result["identical_quality"] = True
    result["note"] = "Seeded null: all models have identical true quality; rho should be near 0."
    return result


__all__ = [
    "BareRankResultError",
    "rankdata_average",
    "spearman",
    "kendall_tau",
    "bootstrap_rank_ci",
    "group_bootstrap_rank_ci",
    "leave_one_model_out_sensitivity",
    "rq1_analysis",
    "assert_rq1_result_complete",
    "format_rq1_result",
    "format_rank_result",
    "rq1_summary",
    "seeded_null_experiment",
]
