"""Conformal Risk Control (CRC) with indicator/weight-based loss.

For any safety claim the loss is
    L = 1[y not in [l, u]] + beta * 1[y > u],  beta >= 1
and lambda_hat = inf{lam : n/(n+1) * Rhat_n(lam) + B/(n+1) <= alpha}
with B = 1 + beta (maximum attainable loss).

Feasibility guard: the smallest attainable left side is B/(n+1) (when Rhat=0).
If alpha < B/(n+1), no lambda exists and the guarantee is vacuous; we raise.

Divergence-based losses exist only behind the ablation flag and always carry
the marker ``not_a_probability_guarantee``.
"""
from __future__ import annotations

from typing import Any

import numpy as np

ABLATION_MARKER = "not_a_probability_guarantee"


class InfeasibleAlphaError(ValueError):
    """alpha is too small for the calibration set size and loss bound."""


def min_achievable_alpha(n: int, B: float) -> float:
    return float(B) / float(n + 1)


def indicator_weight_loss(y: int | float, lower: int | float, upper: int | float, beta: float = 1.0) -> float:
    """L = 1[y not in [l,u]] + beta * 1[y > u], beta >= 1."""
    if beta < 1.0:
        raise ValueError(f"beta must be >= 1, got {beta}")
    inside = (y >= lower) and (y <= upper)
    loss = 0.0 if inside else 1.0
    if y > upper:
        loss += float(beta)
    return float(loss)


def indicator_weight_losses(
    y_true: np.ndarray,
    lowers: np.ndarray,
    uppers: np.ndarray,
    beta: float = 1.0,
) -> np.ndarray:
    """Vectorized loss matrix.  Shapes broadcast to (n,) or (n, m)."""
    if beta < 1.0:
        raise ValueError(f"beta must be >= 1, got {beta}")
    y = np.asarray(y_true, dtype=float)
    l = np.asarray(lowers, dtype=float)
    u = np.asarray(uppers, dtype=float)
    outside = ((y < l) | (y > u)).astype(float)
    under = (y > u).astype(float)
    return outside + float(beta) * under


def divergence_loss(
    y_true: Any,
    probs: Any,
    *,
    ablation: bool = False,
) -> dict[str, Any]:
    """Divergence-based loss — ablation only, never a probability guarantee."""
    if not ablation:
        raise RuntimeError(
            "Divergence-based loss is available only behind the ablation flag "
            f"and carries marker {ABLATION_MARKER!r}."
        )
    p = np.asarray(probs, dtype=float)
    y = np.asarray(y_true, dtype=int)
    eps = 1e-12
    # expected negative log-likelihood of the true class
    loss = float(np.mean(-np.log(np.clip(p[np.arange(len(y)), y], eps, 1.0))))
    return {"loss": loss, "marker": ABLATION_MARKER, "probability_guarantee": False}


def assert_probability_guarantee_allowed(
    loss: str,
    *,
    ablation: bool = False,
    probability_guarantee: bool = False,
) -> None:
    """Raise if a divergence loss is paired with a probability-guarantee claim."""
    if str(loss).lower() == "divergence":
        if not ablation:
            raise RuntimeError(
                "Divergence-based loss requires ablation=true and carries marker "
                f"{ABLATION_MARKER!r}."
            )
        if probability_guarantee:
            raise RuntimeError(
                "A config cannot claim a probability guarantee while using "
                f"divergence-based loss (marker {ABLATION_MARKER!r})."
            )


def crc_lambda_hat(
    losses: np.ndarray,
    lambdas: np.ndarray,
    alpha: float,
    B: float,
) -> float:
    """Return lambda_hat = inf{lam : n/(n+1) Rhat(lam) + B/(n+1) <= alpha}.

    ``losses`` has shape (n, m): column j is the per-sample loss at lambdas[j].
    ``lambdas`` must be sorted ascending and losses monotone non-increasing in lam.
    Solved by binary search on the monotone LHS curve.
    """
    losses = np.asarray(losses, dtype=float)
    lambdas = np.asarray(lambdas, dtype=float)
    if losses.ndim == 1:
        losses = losses[:, None]
    if losses.shape[1] != len(lambdas):
        raise ValueError(f"losses columns ({losses.shape[1]}) != lambdas ({len(lambdas)})")
    n = losses.shape[0]
    if n == 0:
        raise ValueError("No calibration samples")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if B <= 0:
        raise ValueError(f"B must be positive, got {B}")
    floor = min_achievable_alpha(n, B)
    if alpha < floor:
        raise InfeasibleAlphaError(
            f"alpha={alpha} < B/(n+1)={floor:.6f} (n={n}, B={B}): no lambda satisfies "
            "the CRC inequality; the guarantee would be vacuous."
        )
    risks = losses.mean(axis=0)
    lhs = (n / (n + 1.0)) * risks + B / (n + 1.0)
    order = np.argsort(lambdas)
    lambdas_sorted = lambdas[order]
    lhs_sorted = lhs[order]
    # Monotone non-increasing LHS as lambda grows: binary search the first
    # lambda whose LHS is <= alpha.
    lo, hi = 0, len(lambdas_sorted) - 1
    ans: int | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        if lhs_sorted[mid] <= alpha + 1e-12:
            ans = mid
            hi = mid - 1
        else:
            lo = mid + 1
    if ans is None:
        raise InfeasibleAlphaError(
            f"No lambda satisfies CRC inequality at alpha={alpha}; "
            f"minimum LHS={float(lhs_sorted.min()):.6f}."
        )
    return float(lambdas_sorted[ans])


def crc_lambda_hat_binary_search(
    losses: np.ndarray,
    lambdas: np.ndarray,
    alpha: float,
    B: float,
) -> float:
    """Explicit alias for the binary-search CRC solver."""
    return crc_lambda_hat(losses, lambdas, alpha, B)


def empirical_risk(
    y_true: np.ndarray,
    lowers: np.ndarray,
    uppers: np.ndarray,
    beta: float = 1.0,
) -> float:
    return float(np.mean(indicator_weight_losses(y_true, lowers, uppers, beta)))
