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
    marginal_risk: float = 0.0
    per_condition_risk: dict[str, float] = field(default_factory=dict)
    per_grade_risk_vs_alpha: dict[str, dict[str, Any]] = field(default_factory=dict)
    per_condition_risk_vs_alpha: dict[str, dict[str, Any]] = field(default_factory=dict)

    def risk_report(self) -> dict[str, Any]:
        return {
            "alpha": float(self.alpha),
            "marginal_risk": float(self.marginal_risk),
            "per_grade_risk": {str(k): float(v) for k, v in self.per_grade_risk.items()},
            "per_condition_risk": {str(k): float(v) for k, v in self.per_condition_risk.items()},
            "per_grade_risk_vs_alpha": self.per_grade_risk_vs_alpha,
            "per_condition_risk_vs_alpha": self.per_condition_risk_vs_alpha,
        }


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


def assert_c1_contiguity(lower: int, upper: int) -> None:
    if not check_c1_contiguity(lower, upper):
        raise AssertionError(f"C1 violated: interval [{lower}, {upper}] is not contiguous")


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


def assert_c3_nestedness(intervals_by_lambda: Sequence[Sequence[tuple[int, int]]]) -> None:
    if not check_c3_nestedness(intervals_by_lambda):
        raise AssertionError("C3 violated: intervals are not nested as lambda grows")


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
    conditions: Sequence[Any] | None = None,
    groups: Sequence[Any] | None = None,
) -> OrdinalCRCResult:
    """Calibrate lambda_hat for ordinal intervals using the indicator/weight loss.

    Reports per-grade and per-condition empirical risk vs alpha and the
    marginal empirical risk.
    """
    if beta < 1.0:
        raise ValueError(f"beta must be >= 1, got {beta}")
    n = len(grades_by_sample)
    if n == 0:
        raise ValueError("No calibration samples")
    if len(y_true) != n or len(yhats) != n:
        raise ValueError("grades_by_sample, y_true and yhats must have equal length")
    if conditions is not None and len(conditions) != n:
        raise ValueError("conditions must have the same length as calibration samples")
    if groups is not None and len(groups) != n:
        raise ValueError("groups must have the same length as calibration samples")
    condition_values = conditions if conditions is not None else groups
    if condition_values is None:
        condition_values = ["all"] * n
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
    per_condition: dict[str, float] = {}
    cond_arr = np.asarray([str(c) for c in condition_values], dtype=object)
    for c in sorted(set(cond_arr.tolist())):
        mask = cond_arr == c
        if mask.any():
            per_condition[str(c)] = float(np.mean(losses[mask, idx]))
    marginal = float(risks[idx])
    per_grade_vs_alpha = {
        str(g): {
            "risk": float(v),
            "alpha": float(alpha),
            "exceeds_alpha": bool(v > alpha + 1e-12),
        }
        for g, v in per_grade.items()
    }
    per_condition_vs_alpha = {
        str(c): {
            "risk": float(v),
            "alpha": float(alpha),
            "exceeds_alpha": bool(v > alpha + 1e-12),
        }
        for c, v in per_condition.items()
    }
    return OrdinalCRCResult(
        lambda_hat=float(lambda_hat),
        alpha=float(alpha),
        beta=float(beta),
        B=B,
        lambdas=lam_arr,
        calibration_risks=risks,
        empirical_risk_hat=marginal,
        per_grade_risk=per_grade,
        marginal_risk=marginal,
        per_condition_risk=per_condition,
        per_grade_risk_vs_alpha=per_grade_vs_alpha,
        per_condition_risk_vs_alpha=per_condition_vs_alpha,
    )


@dataclass
class MondrianCRCResult:
    """Group-conditional (Mondrian) CRC keyed by grade or shift condition."""

    alpha: float
    beta: float
    key_name: str
    global_result: OrdinalCRCResult
    lambda_by_key: dict[str, float] = field(default_factory=dict)
    risk_by_key: dict[str, float] = field(default_factory=dict)
    feasible_by_key: dict[str, bool] = field(default_factory=dict)
    n_by_key: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": float(self.alpha),
            "beta": float(self.beta),
            "key_name": self.key_name,
            "global_lambda_hat": float(self.global_result.lambda_hat),
            "lambda_by_key": dict(self.lambda_by_key),
            "risk_by_key": dict(self.risk_by_key),
            "feasible_by_key": dict(self.feasible_by_key),
            "n_by_key": dict(self.n_by_key),
            "marginal_risk": float(self.global_result.marginal_risk),
        }


def mondrian_crc_calibrate(
    grades_by_sample: Sequence[Sequence[int]],
    y_true: Sequence[int],
    yhats: Sequence[int],
    keys: Sequence[Any],
    *,
    alpha: float = 0.05,
    beta: float = 1.0,
    lambdas: Sequence[float] | None = None,
    key_name: str = "group",
) -> MondrianCRCResult:
    """Fit one lambda_hat per key (grade or shift condition)."""
    n = len(grades_by_sample)
    if len(keys) != n:
        raise ValueError("keys must have the same length as calibration samples")
    global_result = ordinal_crc_calibrate(
        grades_by_sample, y_true, yhats, alpha=alpha, beta=beta, lambdas=lambdas
    )
    key_strs = [str(k) for k in keys]
    lam_by_key: dict[str, float] = {}
    risk_by_key: dict[str, float] = {}
    feasible_by_key: dict[str, bool] = {}
    n_by_key: dict[str, int] = {}
    for key in sorted(set(key_strs)):
        idxs = [i for i, k in enumerate(key_strs) if k == key]
        n_by_key[key] = len(idxs)
        sub_grades = [grades_by_sample[i] for i in idxs]
        sub_y = [y_true[i] for i in idxs]
        sub_yhat = [yhats[i] for i in idxs]
        try:
            sub = ordinal_crc_calibrate(
                sub_grades, sub_y, sub_yhat, alpha=alpha, beta=beta, lambdas=lambdas
            )
            lam_by_key[key] = float(sub.lambda_hat)
            risk_by_key[key] = float(sub.marginal_risk)
            feasible_by_key[key] = True
        except InfeasibleAlphaError:
            lam = float(global_result.lambda_hat)
            l, u = calibration_intervals(sub_grades, sub_yhat, lam)
            lam_by_key[key] = lam
            risk_by_key[key] = float(
                np.mean(
                    indicator_weight_losses(
                        np.asarray(sub_y, dtype=float),
                        l.astype(float),
                        u.astype(float),
                        beta,
                    )
                )
            )
            feasible_by_key[key] = False
    return MondrianCRCResult(
        alpha=float(alpha),
        beta=float(beta),
        key_name=key_name,
        global_result=global_result,
        lambda_by_key=lam_by_key,
        risk_by_key=risk_by_key,
        feasible_by_key=feasible_by_key,
        n_by_key=n_by_key,
    )


def mondrian_by_grade(
    grades_by_sample: Sequence[Sequence[int]],
    y_true: Sequence[int],
    yhats: Sequence[int],
    *,
    alpha: float = 0.05,
    beta: float = 1.0,
    lambdas: Sequence[float] | None = None,
    key: str = "true",
) -> MondrianCRCResult:
    """Mondrian calibration keyed by true grade (default) or predicted grade."""
    keys = list(y_true) if str(key).lower() in {"true", "y", "label", "grade"} else list(yhats)
    return mondrian_crc_calibrate(
        grades_by_sample,
        y_true,
        yhats,
        keys,
        alpha=alpha,
        beta=beta,
        lambdas=lambdas,
        key_name=f"grade_{key}",
    )


def mondrian_by_condition(
    grades_by_sample: Sequence[Sequence[int]],
    y_true: Sequence[int],
    yhats: Sequence[int],
    conditions: Sequence[Any],
    *,
    alpha: float = 0.05,
    beta: float = 1.0,
    lambdas: Sequence[float] | None = None,
) -> MondrianCRCResult:
    """Mondrian calibration keyed by shift condition name."""
    return mondrian_crc_calibrate(
        grades_by_sample,
        y_true,
        yhats,
        conditions,
        alpha=alpha,
        beta=beta,
        lambdas=lambdas,
        key_name="shift_condition",
    )


group_conditional_calibrate = mondrian_crc_calibrate
mondrian_crc = mondrian_crc_calibrate
group_conditional_calibration = mondrian_crc_calibrate


def empirical_risk_report(
    y_true: Sequence[int],
    lowers: Sequence[int],
    uppers: Sequence[int],
    *,
    beta: float = 1.0,
    alpha: float | None = None,
    grades: Sequence[Any] | None = None,
    conditions: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Report marginal, per-grade and per-condition empirical risk vs alpha."""
    y = np.asarray(y_true, dtype=float)
    l = np.asarray(lowers, dtype=float)
    u = np.asarray(uppers, dtype=float)
    losses = indicator_weight_losses(y, l, u, beta)
    marginal = float(np.mean(losses)) if losses.size else 0.0
    grade_keys = grades if grades is not None else y_true
    g_arr = np.asarray([str(g) for g in grade_keys], dtype=object)
    per_grade = {
        str(g): float(np.mean(losses[g_arr == str(g)])) for g in sorted(set(g_arr.tolist()))
    }
    cond_keys = conditions if conditions is not None else ["all"] * len(y_true)
    c_arr = np.asarray([str(c) for c in cond_keys], dtype=object)
    per_condition = {
        str(c): float(np.mean(losses[c_arr == str(c)])) for c in sorted(set(c_arr.tolist()))
    }
    out: dict[str, Any] = {
        "alpha": alpha,
        "marginal_risk": marginal,
        "per_grade_risk": per_grade,
        "per_condition_risk": per_condition,
    }
    if alpha is not None:
        out["per_grade_risk_vs_alpha"] = {
            k: {"risk": v, "alpha": alpha, "exceeds_alpha": bool(v > alpha + 1e-12)}
            for k, v in per_grade.items()
        }
        out["per_condition_risk_vs_alpha"] = {
            k: {"risk": v, "alpha": alpha, "exceeds_alpha": bool(v > alpha + 1e-12)}
            for k, v in per_condition.items()
        }
    return out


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
    "assert_c1_contiguity",
    "check_c2_point_coverage",
    "assert_c2_point_coverage",
    "check_c3_nestedness",
    "assert_c3_nestedness",
    "calibration_intervals",
    "ordinal_crc_calibrate",
    "MondrianCRCResult",
    "mondrian_crc_calibrate",
    "mondrian_by_grade",
    "mondrian_by_condition",
    "group_conditional_calibrate",
    "group_conditional_calibration",
    "mondrian_crc",
    "empirical_risk_report",
    "ordinal_crc_interval_for_sample",
]
