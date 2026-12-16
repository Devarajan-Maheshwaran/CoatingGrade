from pathlib import Path

import pytest
from pydantic import ValidationError

from cgl.run.config import (
    MatrixSpec,
    RunConfig,
    load_config,
    load_matrix_spec,
)


def _base_kwargs(**over):
    kwargs = dict(
        dataset="vt",
        model="frozen_dinov2_vit_s14_upernet",
        seed=0,
        estimated_vram_gb=6.5,
    )
    kwargs.update(over)
    return kwargs


def test_vram_above_14gb_fails_at_validation():
    with pytest.raises(ValidationError, match="14"):
        RunConfig(**_base_kwargs(estimated_vram_gb=14.5))
    with pytest.raises(ValidationError):
        RunConfig(**_base_kwargs(estimated_vram_gb=0.0))


def test_vram_at_14gb_is_allowed():
    cfg = RunConfig(**_base_kwargs(estimated_vram_gb=14.0))
    assert cfg.estimated_vram_gb == 14.0


def test_qualitative_dataset_and_unknown_names_fail():
    with pytest.raises(ValidationError, match="qualitative_only"):
        RunConfig(**_base_kwargs(dataset="mavecodd"))
    with pytest.raises(ValidationError):
        RunConfig(**_base_kwargs(dataset="nope"))
    with pytest.raises(ValidationError):
        RunConfig(**_base_kwargs(model="severity_head"))


def test_divergence_loss_requires_ablation_flag_and_carries_marker():
    with pytest.raises(ValidationError, match="ablation"):
        RunConfig(**_base_kwargs(conformal={"loss": "divergence"}))
    cfg = RunConfig(**_base_kwargs(conformal={"loss": "divergence", "ablation": True}))
    assert cfg.conformal.loss_marker == "not_a_probability_guarantee"
    assert RunConfig(**_base_kwargs()).conformal.loss_marker == "probability_calibrated"


def test_matrix_plan_refuses_when_over_budget():
    spec = MatrixSpec(
        models=["frozen_dinov2_vit_s14_upernet", "yolov8s-seg"],
        datasets=["vt"],
        shifts=["none"],
        seeds=[0, 1, 2, 3, 4],
        gpu_hours_per_run=4.0,
        budget_gpu_hours=30.0,
    )
    plan = spec.plan()
    assert plan["n_cells"] == 10
    assert plan["estimated_gpu_hours"] == 40.0
    assert plan["refused"] is True
    assert plan["within_budget"] is False
    small = MatrixSpec(
        models=["frozen_dinov2_vit_s14_upernet"],
        datasets=["vt"],
        shifts=["none"],
        seeds=[0],
        gpu_hours_per_run=0.5,
        budget_gpu_hours=30.0,
    )
    assert small.plan()["refused"] is False


def test_shipped_configs_load():
    root = Path(__file__).resolve().parents[1]
    for name in ("frozen_foundation", "yoloseg", "deeplab", "patchcore", "smoke"):
        cfg = load_config(root / "configs" / f"{name}.yaml")
        assert cfg.estimated_vram_gb <= 14.0
    spec, base = load_matrix_spec(root / "configs" / "matrix.yaml")
    assert spec.plan()["refused"] is False
