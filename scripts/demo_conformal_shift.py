"""M4 demo: CRC empirical risk on exchangeable vs deliberately shifted test splits.

Both outcomes are printed.  The exchangeable split should meet the target
alpha (empirical risk <= alpha).  The shifted split is expected to break the
exchangeability assumption and show higher empirical risk.  We report both,
including the bad result under shift.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cgl.conformal.ordinal_crc import (  # noqa: E402
    calibration_intervals,
    indicator_weight_losses,
    ordinal_crc_calibrate,
    point_grade_from_samples,
)


def _make_split(rng: np.random.Generator, n: int, *, k: int = 10, shift: int = 0):
    y_true = rng.integers(0, 6, size=n)
    grades_by_sample = []
    yhats = []
    for y in y_true:
        # K stochastic masks -> K grades around the true severity, optionally
        # weakened by a distribution shift (dirty surface/lower measured area).
        sampled = np.clip(
            np.round(y + shift + rng.normal(0.0, 0.9, size=k)), 0, 5
        ).astype(int)
        g = sampled.tolist()
        grades_by_sample.append(g)
        yhats.append(point_grade_from_samples(g))
    return y_true.tolist(), grades_by_sample, yhats


def _risk(y_true, grades_by_sample, yhats, lam, beta=1.0):
    lowers, uppers = calibration_intervals(grades_by_sample, yhats, lam)
    losses = indicator_weight_losses(
        np.asarray(y_true, dtype=float),
        lowers.astype(float),
        uppers.astype(float),
        beta,
    )
    return float(losses.mean())


def main() -> int:
    rng = np.random.default_rng(2026)
    alpha = 0.10
    beta = 1.0
    k = 10
    n_cal = 900
    n_test = 900

    cal_y, cal_g, cal_yhat = _make_split(rng, n_cal, k=k)
    test_y, test_g, test_yhat = _make_split(rng, n_test, k=k)
    # Deliberately shifted test split: model grade samples are biased low by
    # 2 grades, so y_true falls above the interval more often (under-grading).
    shifted_y, shifted_g, shifted_yhat = _make_split(rng, n_test, k=k, shift=-2)

    result = ordinal_crc_calibrate(
        cal_g, cal_y, cal_yhat, alpha=alpha, beta=beta
    )
    lam = result.lambda_hat
    cal_risk = result.marginal_risk
    exchangeable_risk = _risk(test_y, test_g, test_yhat, lam, beta)
    shifted_risk = _risk(shifted_y, shifted_g, shifted_yhat, lam, beta)

    payload = {
        "alpha": alpha,
        "beta": beta,
        "K": k,
        "n_calibration": n_cal,
        "n_test": n_test,
        "lambda_hat": lam,
        "calibration_risk": cal_risk,
        "exchangeable_test_risk": exchangeable_risk,
        "exchangeable_below_alpha": bool(exchangeable_risk <= alpha),
        "shifted_test_risk": shifted_risk,
        "shifted_risk_increased": bool(shifted_risk > exchangeable_risk),
        "shifted_breaks_guarantee": bool(shifted_risk > alpha),
        "note": (
            "Both outcomes are reported. CRC assumes exchangeability; the "
            "shifted test risk is expected to exceed alpha and is not hidden."
        ),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
