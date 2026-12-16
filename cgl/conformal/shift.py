"""Shift-robust conformal stubs: weighted CP and ACI.

Each stub documents what input it requires and whether this project has it.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

WEIGHTED_CP_NOTE: dict[str, str] = {
    "method": "Weighted conformal prediction under covariate shift",
    "requires": (
        "calibration-to-test likelihood ratio w(x) = p_test(x) / p_cal(x), "
        "estimated from a labelled target-shift set or a validated density-ratio model"
    ),
    "we_have": (
        "no labelled target-shift set in Phase 1 and no validated density-ratio estimator; "
        "only group-level shift metadata (holdout_colour, holdout_chemistry, "
        "holdout_resolution, wet_vs_dry)"
    ),
    "status": "stub",
}

ACI_NOTE: dict[str, str] = {
    "method": "Adaptive Conformal Inference (online alpha update)",
    "requires": "a sequential stream of labelled outcomes y_t to update alpha_t",
    "we_have": (
        "dashboard session streams exist but have no ground-truth grades until rater review; "
        "no labelled stream in Phase 1"
    ),
    "status": "stub",
}


def weighted_conformal_quantile(
    scores: Sequence[float],
    weights: Sequence[float],
    alpha: float,
) -> float:
    """Weighted conformal quantile (implemented; needs density-ratio weights)."""
    s = np.asarray(scores, dtype=float).ravel()
    w = np.asarray(weights, dtype=float).ravel()
    if s.size == 0 or s.size != w.size:
        raise ValueError("scores and weights must be non-empty and same length")
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be non-negative with positive sum")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    order = np.argsort(s)
    s_sorted = s[order]
    w_sorted = w[order]
    cum = np.cumsum(w_sorted) / w_sorted.sum()
    idx = np.where(cum >= 1.0 - alpha - 1e-12)[0]
    if idx.size == 0:
        return float(s_sorted[-1])
    return float(s_sorted[idx[0]])


def weighted_cp(
    scores_cal: Sequence[float],
    weights_cal: Sequence[float] | None,
    alpha: float,
) -> float:
    """Weighted CP under covariate shift.

    Requires calibration-to-test likelihood ratios w(x) = p_test(x) / p_cal(x)
    from a labelled target-shift set or a validated density-ratio model.
    We do NOT have these in Phase 1: no labelled target-shift set and no
    validated density-ratio estimator. Passing weights_cal=None raises.
    """
    if weights_cal is None:
        raise NotImplementedError(
            f"Weighted CP requires {WEIGHTED_CP_NOTE['requires']}. "
            f"We have: {WEIGHTED_CP_NOTE['we_have']}."
        )
    return weighted_conformal_quantile(scores_cal, weights_cal, alpha)


class AdaptiveConformalInference:
    """ACI stub.  alpha_t = alpha_{t-1} + gamma * (alpha_target - err_t).

    Requires a sequential stream of online feedback (labelled outcomes y_t or
    at least a reliable error indicator err_t) to update alpha_t after each
    prediction.  We do NOT have a labelled outcome stream in Phase 1: dashboard
    session logs have no ground-truth grade until rater review.
    """

    note = ACI_NOTE

    def __init__(self, alpha_target: float = 0.05, gamma: float = 0.01):
        if not (0.0 < alpha_target < 1.0):
            raise ValueError("alpha_target must be in (0, 1)")
        self.alpha_target = float(alpha_target)
        self.gamma = float(gamma)
        self.alpha_t = float(alpha_target)
        self.history: list[float] = []

    def update(self, err_t: float) -> float:
        """Update alpha after observing online feedback err_t = 1[y_t not in set_t].

        Requires a labelled outcome y_t (or a trustworthy error flag) for the
        predicted item.  We do not have this online stream in Phase 1.
        """
        self.alpha_t = self.alpha_t + self.gamma * (self.alpha_target - float(err_t))
        self.alpha_t = min(max(self.alpha_t, 1e-4), 1.0 - 1e-4)
        self.history.append(self.alpha_t)
        return self.alpha_t

    def require_labelled_stream(self) -> None:
        raise NotImplementedError(
            f"ACI requires {ACI_NOTE['requires']}. We have: {ACI_NOTE['we_have']}."
        )


def aci_stub_notes() -> dict[str, Any]:
    """Honest input requirements and availability status for both stubs."""
    return {"weighted_cp": WEIGHTED_CP_NOTE, "aci": ACI_NOTE}
