"""Grade-distribution conformal prediction (core method).

K stochastic masks -> K measured areas -> K grades (deterministic mapper)
-> empirical grade distribution -> quantile interval [l, u] -> CRC on the
grade-level indicator/weight loss.
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from cgl.grade.mapper import area_pct, iso_ri
from .ordinal_crc import (
    OrdinalCRCResult,
    empirical_risk_report,
    mondrian_by_condition,
    mondrian_by_grade,
    mondrian_crc_calibrate,
    ordinal_crc_calibrate,
    point_grade_from_samples,
    quantile_interval_from_samples,
)

ALLOWED_K = (1, 5, 10, 20)


def validate_k(k: int) -> int:
    """Grade-distribution CP supports K in {1, 5, 10, 20}."""
    ki = int(k)
    if ki not in ALLOWED_K:
        raise ValueError(f"K must be one of {ALLOWED_K}, got {k!r}")
    return ki


def masks_to_grades(
    masks: Sequence[np.ndarray],
    roi_mask: np.ndarray,
    mapper: Callable[..., Any] | None = None,
) -> list[int]:
    if mapper is None:
        mapper = iso_ri
    grades: list[int] = []
    for mask in masks:
        pct = area_pct(mask, roi_mask)
        result = mapper(pct)
        grades.append(int(result.grade))
    return grades


def point_grade(grades: Sequence[int]) -> int:
    return point_grade_from_samples(grades)


def quantile_interval(grades: Sequence[int], lam: float, yhat: int | None = None) -> tuple[int, int]:
    return quantile_interval_from_samples(grades, lam, yhat)


def grade_distribution_cp(
    grades_by_sample: Sequence[Sequence[int]],
    y_true: Sequence[int],
    yhats: Sequence[int] | None = None,
    *,
    alpha: float = 0.05,
    beta: float = 1.0,
    lambdas: Sequence[float] | None = None,
    k: int | None = None,
    conditions: Sequence[Any] | None = None,
) -> OrdinalCRCResult:
    """Fit lambda_hat on grade distributions (K grades per calibration sample)."""
    if k is not None:
        validate_k(k)
        bad = [len(g) for g in grades_by_sample if len(g) != int(k)]
        if bad:
            raise ValueError(f"Each sample must have exactly K={k} sampled grades")
    if yhats is None:
        yhats = [point_grade_from_samples(g) for g in grades_by_sample]
    return ordinal_crc_calibrate(
        grades_by_sample,
        y_true,
        yhats,
        alpha=alpha,
        beta=beta,
        lambdas=lambdas,
        conditions=conditions,
    )


grade_dist_cp = grade_distribution_cp


def k_masks_interval(
    masks: Sequence[np.ndarray],
    roi_mask: np.ndarray,
    lam: float,
    *,
    mapper: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Convenience end-to-end helper: K masks -> grades -> interval + point grade."""
    grades = masks_to_grades(masks, roi_mask, mapper=mapper)
    yhat = point_grade(grades)
    l, u = quantile_interval(grades, lam, yhat)
    return {"grades": grades, "point_grade": yhat, "lower": l, "upper": u, "lam": float(lam)}
