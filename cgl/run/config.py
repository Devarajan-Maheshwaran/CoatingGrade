"""Pydantic config schema + validation (VRAM budget <= 14 GB, equal tuning budget)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cgl.data.registry import REGISTRY

MODEL_NAMES = {
    "frozen_dinov2_vit_s14_linear",
    "frozen_dinov2_vit_s14_upernet",
    "frozen_dinov2_vit_b14_linear",
    "frozen_dinov2_vit_b14_upernet",
    "yolov8s-seg",
    "yolov8m-seg",
    "deeplabv3plus_resnet50",
    "patchcore_wide_resnet50_2",
}

MAX_VRAM_GB = 14.0
DEFAULT_GPU_BUDGET_HOURS = 30.0


class ConformalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    alpha: float = 0.05
    beta: float = 1.0
    K: int = 10
    loss: Literal["indicator", "divergence"] = "indicator"
    ablation: bool = False
    probability_guarantee: bool = False
    claim_probability_guarantee: bool = False

    @field_validator("alpha")
    @classmethod
    def _alpha_range(cls, v: float) -> float:
        if not (0.0 < v < 1.0):
            raise ValueError("conformal.alpha must be in (0, 1)")
        return v

    @field_validator("beta")
    @classmethod
    def _beta_min(cls, v: float) -> float:
        if v < 1.0:
            raise ValueError("conformal.beta must be >= 1 (asymmetric under-grading loss)")
        return v

    @field_validator("K")
    @classmethod
    def _k_allowed(cls, v: int) -> int:
        if v not in {1, 5, 10, 20}:
            raise ValueError("conformal.K must be in {1, 5, 10, 20}")
        return v

    @model_validator(mode="after")
    def _divergence_guard(self) -> "ConformalConfig":
        if self.loss == "divergence" and not self.ablation:
            raise ValueError(
                "conformal.loss='divergence' is available only with ablation=true and "
                "carries marker 'not_a_probability_guarantee'"
            )
        if self.loss == "divergence" and (
            self.probability_guarantee or self.claim_probability_guarantee
        ):
            raise ValueError(
                "A config cannot claim a probability guarantee while using "
                "divergence-based loss; it carries marker 'not_a_probability_guarantee'."
            )
        if self.loss == "indicator" and self.ablation:
            # ablation flag on indicator loss is harmless; no restriction
            pass
        return self

    @property
    def loss_marker(self) -> str:
        return "not_a_probability_guarantee" if self.loss == "divergence" else "probability_calibrated"


class TuningBudget(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trials: int = Field(default=6, ge=1)
    epochs: int = Field(default=30, ge=1)


class ArtifactStoreConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    backend: Literal["local", "kaggle", "hfhub"] = "local"
    root: str = "artifacts"
    repo_id: str | None = None


class MatrixSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    models: list[str] = Field(min_length=1)
    datasets: list[str] = Field(min_length=1)
    shifts: list[str] = Field(default_factory=lambda: ["none"])
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2, 3, 4])
    gpu_hours_per_run: float = Field(default=0.5, gt=0)
    budget_gpu_hours: float = Field(default=DEFAULT_GPU_BUDGET_HOURS, gt=0)

    @field_validator("models")
    @classmethod
    def _models_known(cls, v: list[str]) -> list[str]:
        unknown = [m for m in v if m not in MODEL_NAMES]
        if unknown:
            raise ValueError(f"Unknown models in matrix: {unknown}. Known: {sorted(MODEL_NAMES)}")
        return v

    @field_validator("datasets")
    @classmethod
    def _datasets_known(cls, v: list[str]) -> list[str]:
        unknown = [d for d in v if d.lower() not in REGISTRY]
        if unknown:
            raise ValueError(f"Unknown datasets in matrix: {unknown}")
        for d in v:
            if REGISTRY[d.lower()].qualitative_only:
                raise ValueError(f"Dataset {d!r} is qualitative_only and cannot enter a metric matrix")
        return v

    def expand(self) -> list[dict[str, Any]]:
        cells: list[dict[str, Any]] = []
        for model in self.models:
            for dataset in self.datasets:
                for shift in self.shifts:
                    for seed in self.seeds:
                        cells.append(
                            {"model": model, "dataset": dataset, "shift": shift, "seed": int(seed)}
                        )
        return cells

    def estimate_gpu_hours(self) -> float:
        return len(self.expand()) * float(self.gpu_hours_per_run)

    def plan(self) -> dict[str, Any]:
        cells = self.expand()
        est = self.estimate_gpu_hours()
        over = est > self.budget_gpu_hours
        return {
            "n_cells": len(cells),
            "cells": cells,
            "gpu_hours_per_run": self.gpu_hours_per_run,
            "estimated_gpu_hours": est,
            "budget_gpu_hours": self.budget_gpu_hours,
            "within_budget": not over,
            "refused": over,
            "refusal_reason": (
                f"estimated {est:.2f} GPU-hours > budget {self.budget_gpu_hours:.2f}"
                if over
                else None
            ),
        }


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str | None = None
    experiment: str = "baseline"
    dataset: str = "vt"
    split_manifest: str | None = None
    data_root: str | None = None
    model: str = "frozen_dinov2_vit_s14_upernet"
    model_kwargs: dict[str, Any] = Field(default_factory=dict)
    seed: int = 0
    resolution: int = Field(default=512, ge=1)
    eval_resolution: int | None = Field(default=None, ge=1)
    estimated_vram_gb: float = Field(default=6.5, gt=0)
    context: Literal["local", "colab", "kaggle"] = "local"
    loader_context: Literal["train", "eval", "calibration"] = "train"
    amp: bool = False
    cpu_subset: int | None = Field(default=None, ge=1)
    probability_guarantee: bool = False
    tuning_budget: TuningBudget = Field(default_factory=TuningBudget)
    conformal: ConformalConfig = Field(default_factory=ConformalConfig)
    artifact_store: ArtifactStoreConfig = Field(default_factory=ArtifactStoreConfig)
    shifts: list[str] = Field(default_factory=list)
    shift: str = "none"
    allow_augmented: bool = False
    acknowledge_provisional: bool = False
    final: bool = False
    matrix: MatrixSpec | None = None
    notes: str = ""

    @field_validator("dataset")
    @classmethod
    def _dataset_known(cls, v: str) -> str:
        key = v.lower()
        if key not in REGISTRY:
            raise ValueError(f"Unknown dataset {v!r}. Known: {sorted(REGISTRY)}")
        if REGISTRY[key].qualitative_only:
            raise ValueError(
                f"Dataset {v!r} is qualitative_only=True and cannot enter a metric run."
            )
        return key

    @field_validator("model")
    @classmethod
    def _model_known(cls, v: str) -> str:
        if v not in MODEL_NAMES:
            raise ValueError(f"Unknown model {v!r}. Known: {sorted(MODEL_NAMES)}")
        return v

    @model_validator(mode="after")
    def _vram_budget(self) -> "RunConfig":
        if self.estimated_vram_gb > MAX_VRAM_GB:
            raise ValueError(
                f"estimated_vram_gb={self.estimated_vram_gb} exceeds the {MAX_VRAM_GB} GB "
                "budget (NFR-C-3): config must fail at validation, not at OOM."
            )
        return self

    @model_validator(mode="after")
    def _resolution_rules(self) -> "RunConfig":
        if self.eval_resolution is not None and int(self.eval_resolution) != int(self.resolution):
            raise ValueError(
                "eval_resolution must equal resolution (fixed crop protocol; "
                "no test-time image shrinking is allowed, NFR-A-1)."
            )
        return self

    @model_validator(mode="after")
    def _loss_claim_rules(self) -> "RunConfig":
        if self.conformal.loss == "divergence" and (
            self.probability_guarantee
            or self.conformal.probability_guarantee
            or self.conformal.claim_probability_guarantee
        ):
            raise ValueError(
                "A config cannot claim a probability guarantee while using "
                "divergence-based loss; it carries marker 'not_a_probability_guarantee'."
            )
        return self

    @model_validator(mode="after")
    def _context_rules(self) -> "RunConfig":
        if self.dataset == "zhoushan" and self.allow_augmented and self.loader_context in {
            "eval",
            "calibration",
        }:
            raise ValueError(
                "Zhoushan allow_augmented=true is refused in eval/calibration contexts; "
                "use unaugmented images only."
            )
        return self

    def canonical_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def config_hash(self) -> str:
        blob = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()


def load_config(path: str | Path) -> RunConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {path} must contain a YAML mapping")
    return RunConfig.model_validate(raw)


def load_matrix_spec(path: str | Path) -> tuple[MatrixSpec, RunConfig | None]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {path} must contain a YAML mapping")
    if "matrix" in raw and raw["matrix"] is not None:
        spec = MatrixSpec.model_validate(raw["matrix"])
        # Validate the rest of the file as a base RunConfig when possible
        base_raw = {k: v for k, v in raw.items() if k != "matrix"}
        try:
            base = RunConfig.model_validate(base_raw)
        except Exception:
            base = None
        return spec, base
    cfg = RunConfig.model_validate(raw)
    spec = cfg.matrix or MatrixSpec(
        models=[cfg.model],
        datasets=[cfg.dataset],
        shifts=[cfg.shift],
        seeds=[cfg.seed],
    )
    return spec, cfg
