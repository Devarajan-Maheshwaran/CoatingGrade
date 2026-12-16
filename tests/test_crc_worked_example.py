import numpy as np
import pytest

from cgl.conformal.crc import (
    ABLATION_MARKER,
    InfeasibleAlphaError,
    crc_lambda_hat,
    divergence_loss,
    indicator_weight_loss,
    min_achievable_alpha,
)
from cgl.conformal.split_cp import conformal_quantile, prediction_set, split_cp


def test_indicator_weight_loss_definition():
    assert indicator_weight_loss(2, 1, 3, beta=1.0) == 0.0
    assert indicator_weight_loss(0, 1, 3, beta=1.0) == 1.0          # below l: coverage miss only
    assert indicator_weight_loss(4, 1, 3, beta=1.0) == 2.0          # above u: 1 + beta
    assert indicator_weight_loss(4, 1, 3, beta=1.5) == 2.5
    with pytest.raises(ValueError):
        indicator_weight_loss(4, 1, 3, beta=0.5)


def test_crc_worked_example_numeric():
    # n=100, beta=1 => B=2.  Rhat(lam) = [0.20, 0.12, 0.04, 0.01] at lam = [0,1,2,3].
    # LHS = n/(n+1)*R + B/(n+1):
    #   lam=0: 0.9901*0.20 + 0.0198 = 0.2178
    #   lam=1: 0.9901*0.12 + 0.0198 = 0.1386
    #   lam=2: 0.9901*0.04 + 0.0198 = 0.0594 > 0.05
    #   lam=3: 0.9901*0.01 + 0.0198 = 0.0297 <= 0.05  => lambda_hat = 3
    n = 100
    risks = [0.20, 0.12, 0.04, 0.01]
    lambdas = np.array([0.0, 1.0, 2.0, 3.0])
    losses = np.zeros((n, len(lambdas)))
    for j, r in enumerate(risks):
        k = int(round(r * n))
        losses[:k, j] = 2.0  # max loss with beta=1, B=1+beta=2
    lam_hat = crc_lambda_hat(losses, lambdas, alpha=0.05, B=2.0)
    assert lam_hat == 3.0


def test_crc_infeasible_alpha_guard():
    assert min_achievable_alpha(100, 2.0) == pytest.approx(2.0 / 101.0)
    assert min_achievable_alpha(44, 2.0) == pytest.approx(2.0 / 45.0)

    # n=44, beta=1 (B=2): floor alpha ~= 0.0444; alpha=0.02 has no feasible lambda.
    losses = np.zeros((44, 2))
    lambdas = np.array([0.0, 1.0])
    with pytest.raises(InfeasibleAlphaError):
        crc_lambda_hat(losses, lambdas, alpha=0.02, B=2.0)
    assert crc_lambda_hat(losses, lambdas, alpha=0.05, B=2.0) == 0.0

    # n=100, B=2: floor alpha ~= 0.0198; alpha=0.01 raises.
    losses100 = np.zeros((100, 2))
    with pytest.raises(InfeasibleAlphaError):
        crc_lambda_hat(losses100, lambdas, alpha=0.01, B=2.0)


def test_divergence_loss_only_behind_ablation_flag():
    probs = np.array([[0.9, 0.1], [0.2, 0.8]])
    y = np.array([0, 1])
    with pytest.raises(RuntimeError):
        divergence_loss(y, probs)
    out = divergence_loss(y, probs, ablation=True)
    assert out["marker"] == ABLATION_MARKER == "not_a_probability_guarantee"
    assert out["probability_guarantee"] is False
    assert out["loss"] > 0


def test_split_conformal_quantile_and_prediction_set():
    scores = list(range(1, 10))  # n=9
    # ceil((9+1)*(1-0.1)) = 9 -> 9th smallest = 9
    assert conformal_quantile(scores, 0.1) == 9.0
    assert split_cp(list(range(1, 101)), 0.05) == 96.0
    assert conformal_quantile([1, 2, 3], 0.0001) == float("inf")
    pset = prediction_set(range(4), lambda y: abs(y - 1) * 0.1, threshold=0.15)
    assert pset == {0, 1, 2}
    from cgl.conformal.split_cp import nonconformity_score, score

    assert score(3.0, 1.5) == 1.5
    assert nonconformity_score(3.0, 1.5) == 1.5


def test_divergence_loss_config_cannot_claim_probability_guarantee():
    from pydantic import ValidationError

    from cgl.conformal.crc import assert_probability_guarantee_allowed
    from cgl.run.config import RunConfig

    with pytest.raises(RuntimeError):
        assert_probability_guarantee_allowed("divergence", ablation=True, probability_guarantee=True)
    base = dict(dataset="vt", model="frozen_dinov2_vit_s14_linear", estimated_vram_gb=1.0)
    with pytest.raises(ValidationError, match="probability guarantee"):
        RunConfig(
            **base,
            conformal={
                "loss": "divergence",
                "ablation": True,
                "probability_guarantee": True,
            },
        )
    with pytest.raises(ValidationError, match="probability guarantee"):
        RunConfig(
            **base,
            conformal={"loss": "divergence", "ablation": True},
            probability_guarantee=True,
        )


def test_shift_stub_notes_are_honest():
    from cgl.conformal.shift import aci_stub_notes, weighted_cp

    notes = aci_stub_notes()
    assert "likelihood ratio" in notes["weighted_cp"]["requires"].lower()
    assert "no labelled target-shift set" in notes["weighted_cp"]["we_have"].lower()
    assert "online" in notes["aci"]["requires"].lower() or "sequential" in notes["aci"]["requires"].lower()
    assert "ground-truth" in notes["aci"]["we_have"].lower()
    with pytest.raises(NotImplementedError):
        weighted_cp([1.0, 2.0], None, 0.1)
