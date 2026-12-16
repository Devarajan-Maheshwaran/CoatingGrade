"""Ordinal Conformal Risk Control: contiguous interval [l, u] with C1/C2/C3.

C1 contiguity: every returned interval is an integer pair [l, u], l <= u, so the
covered grade set has no gaps.
C2 point-prediction coverage: deterministic per-instance assertion l <= yhat <= u
for every sample.  True-label coverage / empirical risk is checked separately.
C3 nestedness: as lambda increases, [l, u] only grows (l non-increasing,
u non-decreasing) for each sample.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .crc import InfeasibleAlphaError, crc_lambda_hat, indicator_weight_loss, indicator_weight_losses


@dataclass(frozen=True)
class OrdinalInterval:
    lower: int
    upper: int
    lam: float


@dataclass
class OrdinalCRCResult:
    lambda_hat: float
    alpha: float
    beta: float
    B: float
    lambdas: np.ndarray
    calibration_risks: np.ndarray
    empirical_risk_hat: float
    per_grade_risk: dict[int, float] = field(default_factory=dict)


def point_grade_from_samples(grades: Sequence[int]) -> int:
    """Point grade from K sampled grades: rounded median (deterministic)."""
    arr = sorted(int(g) for g in grades)
    if not arr:
        raise ValueError("No grades")
    mid = len(arr) // 2
    if len(arr) % 2 == 1:
        return arr[mid]
    avg = (arr[mid - 1] + arr[mid]) / 2.0
    return int(np.floor(avg + 0.5))


def quantile_interval_from_samples(
    grades: Sequence[int],
    lam: float,
    yhat: int | None = None,
    *,
    min_grade: int = 0,
    max_grade: int = 5,
) -> tuple[int, int]:
    """l = Q_((1-lam)/2), u = Q_((1+lam)/2) over K sampled grades, clamped to include yhat.

    Conservative index rounding guarantees nestedness (C3) as lambda grows.
    """
    arr = sorted(int(g) for g in grades)
    if not arr:
        raise ValueError("No sampled grades")
    if not (0.0 <= lam <= 1.0):
        raise ValueError(f"lam must be in [0, 1], got {lam}")
    k = len(arr)
    lo_q = (1.0 - lam) / 2.0
    hi_q = (1.0 + lam) / 2.0
    l_idx = int(np.floor(lo_q * (k - 1)))
    u_idx = int(np.ceil(hi_q * (k - 1)))
    l_idx = min(max(l_idx, 0), k - 1)
    u_idx = min(max(u_idx, 0), k - 1)
    lower = arr[l_idx]
    upper = arr[u_idx]
    if lower > upper:
        lower, upper = upper, lower
    if yhat is not None:
        # C2: deterministic point-prediction containment
        lower = min(lower, int(yhat))
        upper = max(upper, int(yhat))
    lower = max(min_grade, lower)
    upper = min(max_grade, upper)
    lower = min(lower, upper)
    return int(lower), int(upper)


def check_c1_contiguity(lower: int, upper: int) -> bool:
    return isinstance(lower, (int, np.integer)) and isinstance(upper, (int, np.integer)) and lower <= upper


def check_c2_point_coverage(lowers: np.ndarray, uppers: np.ndarray, yhats: np.ndarray) -> bool:
    lowers = np.asarray(lowers)
    uppers = np.asarray(uppers)
    yhats = np.asarray(yhats)
    return bool(np.all(lowers <= yhats) and np.all(yhats <= uppers))


def assert_c2_point_coverage(lowers: np.ndarray, uppers: np.ndarray, yhats: np.ndarray) -> None:
    if not check_c2_point_coverage(lowers, uppers, yhats):
        raise AssertionError("C2 violated: point prediction yhat is outside [l, u]")


def check_c3_nestedness(intervals_by_lambda: Sequence[Sequence[tuple[int, int]]]) -> bool:
    """intervals_by_lambda: indexed by increasing lambda, each list over samples."""
    if not intervals_by_lambda:
        return True
    m = len(intervals_by_lambda[0])
    for j in range(1, len(intervals_by_lambda)):
        prev = intervals_by_lambda[j - 1]
        cur = intervals_by_lambda[j]
        if len(cur) != m:
            return False
        for i in range(m):
            if cur[i][0] > prev[i][0] or cur[i][1] < prev[i][1]:
                return False
    return True


def default_lambda_grid(n_grid: int = 101) -> np.ndarray:
    return np.linspace(0.0, 1.0, int(n_grid))


def calibration_intervals(
    grades_by_sample: Sequence[Sequence[int]],
    yhats: Sequence[int],
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    lowers, uppers = [], []
    for grades, yhat in zip(grades_by_sample, yhats):
        l, u = quantile_interval_from_samples(grades, lam, yhat)
        lowers.append(l)
        uppers.append(u)
    return np.asarray(lowers, dtype=int), np.asarray(uppers, dtype=int)


def ordinal_crc_calibrate(
    grades_by_sample: Sequence[Sequence[int]],
    y_true: Sequence[int],
    yhats: Sequence[int],
    *,
    alpha: float = 0.05,
    beta: float = 1.0,
    lambdas: Sequence[float] | None = None,
) -> OrdinalCRCResult:
    """Calibrate lambda_hat for ordinal intervals using the indicator/weight loss."""
    if beta < 1.0:
        raise ValueError(f"beta must be >= 1, got {beta}")
    n = len(grades_by_sample)
    if n == 0:
        raise ValueError("No calibration samples")
    if len(y_true) != n or len(yhats) != n:
        raise ValueError("grades_by_sample, y_true and yhats must have equal length")
    lam_arr = np.asarray(sorted(set(float(x) for x in (lambdas if lambdas is not None else default_lambda_grid()))), dtype=float)
    if lam_arr.size == 0:
        raise ValueError("Empty lambda grid")
    B = 1.0 + float(beta)
    losses = np.zeros((n, len(lam_arr)), dtype=float)
    for j, lam in enumerate(lam_arr):
        l, u = calibration_intervals(grades_by_sample, yhats, float(lam))
        losses[:, j] = indicator_weight_losses(
            np.asarray(y_true, dtype=float), l.astype(float), u.astype(float), beta
        )
    lambda_hat = crc_lambda_hat(losses, lam_arr, alpha, B)
    idx = int(np.where(np.isclose(lam_arr, lambda_hat))[0][0])
    risks = losses.mean(axis=0)
    l_hat, u_hat = calibration_intervals(grades_by_sample, yhats, lambda_hat)
    per_grade: dict[int, float] = {}
    yt = np.asarray(y_true)
    for g in sorted(set(int(v) for v in yt)):
        mask = yt == g
        if mask.any():
            per_grade[g] = float(np.mean(losses[mask, idx]))
    return OrdinalCRCResult(
        lambda_hat=float(lambda_hat),
        alpha=float(alpha),
        beta=float(beta),
        B=B,
        lambdas=lam_arr,
        calibration_risks=risks,
        empirical_risk_hat=float(risks[idx]),
        per_grade_risk=per_grade,
    )


def ordinal_crc_interval_for_sample(
    grades: Sequence[int],
    lam: float,
    yhat: int | None = None,
) -> OrdinalInterval:
    l, u = quantile_interval_from_samples(grades, lam, yhat)
    return OrdinalInterval(lower=l, upper=u, lam=float(lam))


__all__ = [
    "OrdinalInterval",
    "OrdinalCRCResult",
    "InfeasibleAlphaError",
    "point_grade_from_samples",
    "quantile_interval_from_samples",
    "check_c1_contiguity",
    "check_c2_point_coverage",
    "assert_c2_point_coverage",
    "check_c3_nestedness",
    "calibration_intervals",
    "ordinal_crc_calibrate",
    "ordinal_crc_interval_for_sample",
]
