import warnings

import numpy as np
import pytest

from cgl.conformal.grade_dist import masks_to_grades, quantile_interval as gd_quantile_interval
from cgl.conformal.ordinal_crc import (
    assert_c1_contiguity,
    assert_c2_point_coverage,
    assert_c3_nestedness,
    calibration_intervals,
    check_c1_contiguity,
    check_c2_point_coverage,
    check_c3_nestedness,
    empirical_risk_report,
    mondrian_by_condition,
    mondrian_by_grade,
    ordinal_crc_calibrate,
    point_grade_from_samples,
    quantile_interval_from_samples,
)
from cgl.grade.mapper import ProvisionalThresholdWarning


def test_c1_contiguity():
    rng = np.random.default_rng(0)
    for _ in range(100):
        k = int(rng.integers(1, 21))
        grades = rng.integers(0, 6, size=k).tolist()
        lam = float(rng.random())
        yhat = int(rng.integers(0, 6))
        l, u = quantile_interval_from_samples(grades, lam, yhat)
        assert check_c1_contiguity(l, u)
        assert isinstance(l, int) and isinstance(u, int)
        # the interval covers exactly the contiguous set of integers l..u (no gaps)
        covered = set(range(l, u + 1))
        assert all(isinstance(g, int) for g in covered)
        assert min(covered) == l and max(covered) == u


def test_c2_point_prediction_coverage_is_hard_invariant():
    rng = np.random.default_rng(1)
    for _ in range(200):
        k = int(rng.integers(1, 21))
        grades = rng.integers(0, 6, size=k).tolist()
        lam = float(rng.random())  # includes small lambda where C2 would fail without clamp
        yhat = int(rng.integers(0, 6))
        l, u = quantile_interval_from_samples(grades, lam, yhat)
        assert l <= yhat <= u
    # explicit clamp case: all K grades are 0, yhat = 5, lam = 0
    assert quantile_interval_from_samples([0] * 10, 0.0, 5) == (0, 5)
    lowers = np.array([0, 2])
    uppers = np.array([1, 2])
    yhats = np.array([1, 2])
    assert check_c2_point_coverage(lowers, uppers, yhats) is True
    assert_c2_point_coverage(lowers, uppers, yhats)
    assert check_c2_point_coverage(np.array([0]), np.array([1]), np.array([2])) is False
    with pytest.raises(AssertionError, match="C2"):
        assert_c2_point_coverage(np.array([0]), np.array([1]), np.array([2]))


def test_c3_nestedness_as_lambda_grows():
    rng = np.random.default_rng(2)
    samples_grades = [rng.integers(0, 6, size=10).tolist() for _ in range(30)]
    yhats = [point_grade_from_samples(g) for g in samples_grades]
    lambdas = np.linspace(0.0, 1.0, 51)
    by_lam = []
    for lam in lambdas:
        l, u = calibration_intervals(samples_grades, yhats, float(lam))
        by_lam.append(list(zip(l.tolist(), u.tolist())))
    assert check_c3_nestedness(by_lam) is True
    # break nestedness deliberately -> check must fail
    broken = [by_lam[0], [(a + 1, b) for a, b in by_lam[1]]]
    assert check_c3_nestedness(broken) is False


def test_empirical_risk_meets_alpha_separately_from_c2():
    rng = np.random.default_rng(3)
    n = 300
    y_true = rng.integers(0, 6, size=n)
    grades_by_sample = []
    yhats = []
    for y in y_true:
        g = np.clip(np.round(y + rng.normal(0.0, 0.8, size=10)), 0, 5).astype(int).tolist()
        grades_by_sample.append(g)
        yhats.append(point_grade_from_samples(g))
    alpha = 0.10
    result = ordinal_crc_calibrate(
        grades_by_sample, y_true.tolist(), yhats, alpha=alpha, beta=1.0
    )
    assert result.empirical_risk_hat <= alpha + 1e-9
    l, u = calibration_intervals(grades_by_sample, yhats, result.lambda_hat)
    assert check_c2_point_coverage(l, u, np.asarray(yhats))
    assert check_c1_contiguity(int(l.min()), int(u.max()))
    coverage = float(np.mean((l <= y_true) & (y_true <= u)))
    assert coverage >= 1.0 - alpha - 1e-9


def test_grade_distribution_from_masks_to_interval():
    roi = np.ones((10, 10), dtype=np.uint8)
    empty = np.zeros((10, 10), dtype=np.uint8)
    small = np.zeros((10, 10), dtype=np.uint8)
    small[:2, :2] = 1  # 4 % -> Ri 4 (> 1, <= 8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ProvisionalThresholdWarning)
        grades = masks_to_grades([empty, small, small], roi)
    assert grades == [0, 4, 4]
    l, u = gd_quantile_interval(grades, 0.9, yhat=4)
    assert l <= 4 <= u


def test_assert_c1_c2_c3_helpers():
    assert_c1_contiguity(2, 4)
    with pytest.raises(AssertionError, match="C1"):
        assert_c1_contiguity(4, 2)
    assert_c3_nestedness([[(1, 2)], [(0, 3)]])
    with pytest.raises(AssertionError, match="C3"):
        assert_c3_nestedness([[(1, 2)], [(2, 3)]])


def test_per_grade_and_per_condition_risk_report_vs_alpha():
    rng = np.random.default_rng(12)
    n = 300
    y_true = rng.integers(0, 6, size=n)
    conditions = ["clean" if i % 2 == 0 else "dirty" for i in range(n)]
    grades_by_sample = []
    yhats = []
    for y in y_true:
        g = np.clip(np.round(y + rng.normal(0.0, 0.7, size=10)), 0, 5).astype(int).tolist()
        grades_by_sample.append(g)
        yhats.append(point_grade_from_samples(g))
    alpha = 0.10
    res = ordinal_crc_calibrate(
        grades_by_sample,
        y_true.tolist(),
        yhats,
        alpha=alpha,
        beta=1.0,
        conditions=conditions,
    )
    assert res.marginal_risk <= alpha + 1e-9
    assert set(res.per_condition_risk) == {"clean", "dirty"}
    assert set(res.per_grade_risk)
    report = res.risk_report()
    assert report["alpha"] == alpha
    assert "marginal_risk" in report
    assert report["per_grade_risk_vs_alpha"]
    assert report["per_condition_risk_vs_alpha"]
    l, u = calibration_intervals(grades_by_sample, yhats, res.lambda_hat)
    standalone = empirical_risk_report(
        y_true.tolist(), l.tolist(), u.tolist(), beta=1.0, alpha=alpha, conditions=conditions
    )
    assert standalone["marginal_risk"] == pytest.approx(res.marginal_risk)
    assert standalone["per_condition_risk"] == pytest.approx(res.per_condition_risk)


def test_mondrian_by_grade_and_condition():
    rng = np.random.default_rng(13)
    n = 600
    y_true = rng.integers(0, 6, size=n)
    conditions = ["clean" if i % 2 == 0 else "dirty" for i in range(n)]
    grades_by_sample = []
    yhats = []
    for y in y_true:
        g = np.clip(np.round(y + rng.normal(0.0, 0.6, size=10)), 0, 5).astype(int).tolist()
        grades_by_sample.append(g)
        yhats.append(point_grade_from_samples(g))
    by_grade = mondrian_by_grade(
        grades_by_sample, y_true.tolist(), yhats, alpha=0.10, beta=1.0
    )
    assert by_grade.key_name == "grade_true"
    assert set(by_grade.lambda_by_key) == {str(g) for g in set(y_true.tolist())}
    assert by_grade.global_result.marginal_risk <= 0.10 + 1e-9
    by_cond = mondrian_by_condition(
        grades_by_sample, y_true.tolist(), yhats, conditions, alpha=0.10, beta=1.0
    )
    assert by_cond.key_name == "shift_condition"
    assert set(by_cond.lambda_by_key) == {"clean", "dirty"}
    assert all(isinstance(v, float) for v in by_cond.risk_by_key.values())
