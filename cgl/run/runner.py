"""Checkpoint/resume experiment runner.  All state is on disk, never only in memory.

The CPU stub generates deterministic synthetic samples from the seed so a run
can be killed mid-epoch and resumed with bit-identical final metrics.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import uuid
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from cgl.conformal.ordinal_crc import (
    default_lambda_grid,
    ordinal_crc_calibrate,
    point_grade_from_samples,
    quantile_interval_from_samples,
    calibration_intervals,
)
from cgl.conformal.crc import indicator_weight_losses
from cgl.grade.mapper import iso_ri, is_boundary_adjacent
from cgl.grade import thresholds as T
from cgl.metrics.detection import dice, miou, pixel_precision_recall
from cgl.metrics.grading import boundary_split, grading_metrics
from cgl.models import (
    EqualBudgetTuner,
    FeatureCache,
    amp_parity_check,
    assert_no_test_time_shrinking,
    assert_resolution_equal,
    build_model,
    resolution_record,
)
from cgl.splits.assertions import run_leakage_suite
from cgl.splits.group_split import REQUIRED_SPLITS, load_manifest

from .artifact_store import ArtifactStore
from .config import RunConfig


class InterruptedRun(RuntimeError):
    """Simulated session kill after a checkpoint was written."""


class RunStateError(RuntimeError):
    pass


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


def _library_versions() -> dict[str, str]:
    versions = {"python": platform.python_version(), "numpy": np.__version__}
    try:
        import pydantic

        versions["pydantic"] = pydantic.__version__
    except Exception:
        pass
    try:
        import yaml

        versions["pyyaml"] = yaml.__version__
    except Exception:
        pass
    return versions


def _grade(area_pct_value: float) -> int:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return int(iso_ri(area_pct_value).grade)


def _cuda_available() -> bool:
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return False


class Runner:
    def __init__(
        self,
        config: RunConfig,
        store: ArtifactStore,
        *,
        run_id: str | None = None,
        interrupt_at_step: int | None = None,
    ):
        self.config = config
        self.store = store
        self.run_id = run_id or config.run_id or f"{config.experiment}-{config.model}-s{config.seed}-{uuid.uuid4().hex[:8]}"
        self.interrupt_at_step = interrupt_at_step
        self.run_dir = f"runs/{self.run_id}"
        self._steps_per_epoch = 2
        self._n_samples = 300
        self._n_groups = 60
        self.resolution_info = resolution_record(config.resolution, config.eval_resolution)
        self.model = build_model(
            config.model,
            resolution=config.resolution,
            **dict(config.model_kwargs),
        )
        assert_resolution_equal(config.resolution, config.eval_resolution)
        assert_resolution_equal(self.model.resolution, config.resolution)
        cache_root = Path(
            getattr(store, "root", None) or Path(config.artifact_store.root)
        ) / "cache" / "features"
        self.feature_cache = FeatureCache(cache_root)

    # ------------------------------------------------------------------ state
    def _load_split_manifest(self):
        """Load the configured split manifest.  Training never recomputes splits."""
        manifest_path = self.config.split_manifest
        if not manifest_path:
            return None
        path = Path(manifest_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Split manifest not found: {path}. Run `cgl splits make` first; "
                "training reads only the manifest."
            )
        manifest = load_manifest(path)
        if manifest.dataset_id and manifest.dataset_id != self.config.dataset:
            raise ValueError(
                f"Split manifest dataset_id={manifest.dataset_id!r} does not match "
                f"config dataset={self.config.dataset!r}"
            )
        return manifest

    def _state_path(self) -> str:
        return f"{self.run_dir}/state.json"

    def _write_state(self, state: dict[str, Any]) -> None:
        self.store.put_json(self._state_path(), state)

    def _load_state(self) -> dict[str, Any] | None:
        if not self.store.exists(self._state_path()):
            return None
        return self.store.get_json(self._state_path())

    def _init_run(self) -> dict[str, Any]:
        cfg = self.config
        manifest = self._load_split_manifest()
        # Grep-level guard: NFR-A-1 fixed-resolution protocol.
        assert_no_test_time_shrinking(Path(__file__).resolve().parents[1])
        tuner = EqualBudgetTuner(cfg.tuning_budget, seed=int(cfg.seed))
        tuning_result = tuner.tune(self.model)
        meta = {
            "run_id": self.run_id,
            "config_hash": cfg.config_hash(),
            "config": cfg.canonical_dict(),
            "git_sha": _git_sha(),
            "library_versions": _library_versions(),
            "seed": cfg.seed,
            "model": self.model.describe(),
            "tuning_budget": tuning_result["budget"],
            "tuning": tuning_result,
            "resolution_protocol": self.resolution_info,
            "amp": bool(cfg.amp),
            "feature_cache_root": str(self.feature_cache.root),
            "standards_edition": {
                "iso_4628_3": T.ISO_RI_EDITION,
                "provisional": True,
                "high_impact_unverified": T.HIGH_IMPACT_UNVERIFIED,
                "warning": "PROVISIONAL thresholds — verify against purchased ISO 4628-3:2024",
            },
            "manifest_hash": manifest.hash() if manifest is not None else cfg.config_hash(),
            "split_manifest": cfg.split_manifest,
        }
        self.store.put_json(f"{self.run_dir}/manifest.json", meta)
        self.store.put_json(f"{self.run_dir}/config.json", cfg.canonical_dict())
        state = {
            "run_id": self.run_id,
            "config_hash": cfg.config_hash(),
            "status": "running",
            "stage": "train",
            "epoch": 1,
            "step_in_epoch": 0,
            "global_step": 0,
            "params": [0.0, 0.0, 0.0, 0.0],
            "training_complete": False,
            "tuning": tuning_result,
            "resolution_protocol": self.resolution_info,
            "amp_parity": None,
            "calibration": None,
            "metrics": None,
        }
        self._write_state(state)
        return state

    # -------------------------------------------------------------- dataset
    def _dataset(self) -> dict[str, Any]:
        """Deterministic CPU feature data using manifest splits when configured.

        When ``split_manifest`` is set, split membership, image ids and group ids
        come only from the immutable manifest.  The small synthetic feature array
        is a CPU test stub, not dataset content.
        """
        seed = int(self.config.seed)
        rng = np.random.default_rng(seed * 1000003 + 17)
        manifest = self._load_split_manifest()
        splits: dict[str, list[int]] = {"train": [], "calibration": [], "test": []}
        groups: list[str] = []
        sample_ids: list[str] = []
        if manifest is None:
            n = self._n_samples
            if self.config.cpu_subset and not _cuda_available():
                n = min(n, int(self.config.cpu_subset))
            groups = [f"g{i // 5:03d}" for i in range(n)]
            sample_ids = [f"syn_{i}" for i in range(n)]
            unique_groups = sorted(set(groups))
            perm_rng = np.random.default_rng(seed * 7919 + 3)
            perm = list(perm_rng.permutation(unique_groups))
            n_g = len(unique_groups)
            n_train = int(round(0.6 * n_g))
            n_cal = int(round(0.2 * n_g))
            train_groups = set(perm[:n_train])
            cal_groups = set(perm[n_train : n_train + n_cal])
            for i, g in enumerate(groups):
                if g in train_groups:
                    splits["train"].append(i)
                elif g in cal_groups:
                    splits["calibration"].append(i)
                else:
                    splits["test"].append(i)
        else:
            for split in REQUIRED_SPLITS:
                if split not in manifest.splits:
                    raise ValueError(f"Manifest missing required split {split!r}")
                split_groups = manifest.splits[split].get("groups", [])
                for image_id in manifest.splits[split].get("images", []):
                    idx = len(groups)
                    group = manifest.image_to_group.get(image_id)
                    if not group:
                        group = split_groups[0] if split_groups else f"g{idx:03d}"
                    groups.append(str(group))
                    sample_ids.append(str(image_id))
                    splits[split].append(idx)
            n = len(groups)
            if n == 0:
                raise ValueError("Split manifest contains no images")
        areas = rng.uniform(0.0, 12.0, size=n).astype(float)
        # include exact-boundary samples and severe grades
        anchors = [0.0, 0.05, 0.5, 1.0, 8.0, 10.0, 20.0, 40.0]
        for i, a in enumerate(anchors[:n]):
            areas[i] = a
        true_grades = np.array([_grade(float(a)) for a in areas], dtype=int)
        sample_noise = np.random.default_rng(seed * 31 + 99).standard_normal(n) * 0.08

        # Precompute frozen features once per (dataset, backbone, resolution).
        # The cache key excludes seed and head, so later seeds/heads reuse it.
        for idx, sid in enumerate(sample_ids):
            content = np.asarray([idx, idx * 0.5, idx * 0.25], dtype=np.float32)
            key = self.feature_cache.make_key(
                backbone=self.model.backbone_name,
                resolution=int(self.config.resolution),
                dataset_id=self.config.dataset,
                sample_id=sid,
                content_hash=self.feature_cache.content_hash(content),
                head=self.model.name,
                seed=int(self.config.seed),
            )
            self.feature_cache.get_or_compute(key, lambda c=content: c)
        return {
            "areas": areas,
            "true_grades": true_grades,
            "groups": groups,
            "splits": splits,
            "sample_noise": sample_noise,
            "anchor_mask": np.array([is_boundary_adjacent(float(a)) for a in areas], dtype=bool),
            "feature_cache": self.feature_cache.stats(),
        }

    def _predict_areas(self, areas: np.ndarray, noise: np.ndarray, params: list[float]) -> np.ndarray:
        scale = 1.0 + 0.02 * float(params[0]) + 0.01 * float(params[1])
        return np.maximum(0.0, areas * np.clip(scale + noise, 0.2, 2.5))

    def _k_grades(self, pred_area: float, params: list[float], idx: int, k: int) -> list[int]:
        rng = np.random.default_rng(
            int(self.config.seed) * 104729 + idx * 101 + int(1000 * abs(float(params[0])))
        )
        mult = np.clip(1.0 + rng.normal(0.0, 0.12, size=k), 0.3, 2.0)
        return [_grade(max(0.0, pred_area * float(m))) for m in mult]

    # -------------------------------------------------------------------- run
    def run(self) -> dict[str, Any]:
        cfg = self.config
        cfg_hash = cfg.config_hash()
        manifest = self._load_split_manifest()
        if manifest is not None:
            # FR-S-3: leakage assertions run before any training.
            run_leakage_suite(manifest)
        state = self._load_state()
        if state is None:
            state = self._init_run()
        else:
            if state.get("config_hash") != cfg_hash:
                raise RunStateError(
                    "Config hash does not match the checkpoint on disk; refusing to resume."
                )
            if state.get("status") == "completed":
                return state.get("metrics", {})

        # -------- train (checkpoint every step + epoch end) --------
        total_epochs = int(cfg.tuning_budget.epochs)
        if not state.get("training_complete", False):
            state["status"] = "running"
            while state["epoch"] <= total_epochs:
                # derive RNG per step from seed+epoch+step (resume-safe)
                ep = int(state["epoch"])
                st = int(state["step_in_epoch"]) + 1
                selected = (state.get("tuning") or {}).get("selected", {})
                lr = float(selected.get("lr", 1e-3) or 1e-3)
                tuning_sig = int(abs(lr) * 1e6) + int(selected.get("batch_size", 8) or 8)
                tuning_sig += sum(ord(c) for c in str(selected.get("schedule", "")))
                rng = np.random.default_rng(int(cfg.seed) * 10007 + ep * 101 + st + tuning_sig)
                grad = rng.standard_normal(len(state["params"])) * 0.01
                state["params"] = [
                    float(0.99 * p + 0.01 * g) for p, g in zip(state["params"], grad)
                ]
                state["step_in_epoch"] = st
                state["global_step"] = int(state["global_step"]) + 1
                if st >= self._steps_per_epoch:
                    state["epoch"] = ep + 1
                    state["step_in_epoch"] = 0
                self._write_state(state)
                if (
                    self.interrupt_at_step is not None
                    and int(state["global_step"]) == int(self.interrupt_at_step)
                ):
                    state["status"] = "interrupted"
                    self._write_state(state)
                    raise InterruptedRun(
                        f"Simulated kill after global_step={state['global_step']} "
                        f"(state saved at {self._state_path()})"
                    )
            state["training_complete"] = True
            state["stage"] = "calibration"
            state["status"] = "calibrated_pending"
            self._write_state(state)

        # -------- calibrate --------
        data = self._dataset()
        params = state["params"]
        if state.get("calibration") is None:
            cal_idx = data["splits"]["calibration"]
            pred_areas = self._predict_areas(
                data["areas"][cal_idx], data["sample_noise"][cal_idx], params
            )
            k = int(cfg.conformal.K)
            grades_by_sample = [
                self._k_grades(float(a), params, int(i), k) for a, i in zip(pred_areas, cal_idx)
            ]
            yhats = [point_grade_from_samples(g) for g in grades_by_sample]
            y_true = [int(data["true_grades"][i]) for i in cal_idx]
            result = ordinal_crc_calibrate(
                grades_by_sample,
                y_true,
                yhats,
                alpha=float(cfg.conformal.alpha),
                beta=float(cfg.conformal.beta),
                lambdas=default_lambda_grid(51),
            )
            calib = {
                "lambda_hat": result.lambda_hat,
                "alpha": result.alpha,
                "beta": result.beta,
                "B": result.B,
                "empirical_risk_hat": result.empirical_risk_hat,
                "per_grade_risk": {str(k2): v for k2, v in result.per_grade_risk.items()},
                "per_condition_risk": {
                    str(k2): v for k2, v in result.per_condition_risk.items()
                },
                "marginal_risk": float(result.marginal_risk),
                "per_grade_risk_vs_alpha": result.per_grade_risk_vs_alpha,
                "per_condition_risk_vs_alpha": result.per_condition_risk_vs_alpha,
                "n_calibration": len(cal_idx),
                "n_calibration_groups": len({data["groups"][i] for i in cal_idx}),
                "loss": cfg.conformal.loss,
                "loss_marker": cfg.conformal.loss_marker,
            }
            state["calibration"] = calib
            self.store.put_json(f"{self.run_dir}/calibration.json", calib)
            self._write_state(state)

        calib = state["calibration"]

        # -------- AMP FP16 vs FP32 parity measurement (logged) --------
        amp_parity = state.get("amp_parity")
        if amp_parity is None:
            grid = np.linspace(0.0, 255.0, 32 * 32, dtype=np.float32).reshape(32, 32)
            parity_images = [grid, np.flip(grid, axis=1), np.roll(grid, 3, axis=0)]
            amp_parity = amp_parity_check(self.model, parity_images)
            state["amp_parity"] = amp_parity
            self.store.put_json(f"{self.run_dir}/amp_parity.json", amp_parity)
            self._write_state(state)

        # -------- test is gated on --final after calibration is frozen --------
        if not cfg.final:
            state["status"] = "awaiting_final"
            metrics = {
                "run_id": self.run_id,
                "model": cfg.model,
                "dataset": cfg.dataset,
                "seed": int(cfg.seed),
                "seed_count": 1,
                "track": "A",
                "stage": "calibrated",
                "status": "awaiting_final",
                "message": "Test set not evaluated: pass final=true to unlock test after calibration is frozen.",
                "model_meta": self.model.describe(),
                "resolution_protocol": state.get("resolution_protocol", self.resolution_info),
                "tuning": state.get("tuning"),
                "feature_cache": data.get("feature_cache"),
                "amp_parity": amp_parity,
                "calibration": calib,
                "provenance": _provenance_dict(),
            }
            state["metrics"] = metrics
            self.store.put_json(f"{self.run_dir}/metrics.json", metrics)
            self._write_state(state)
            return metrics

        test_idx = data["splits"]["test"]
        pred_areas = self._predict_areas(
            data["areas"][test_idx], data["sample_noise"][test_idx], params
        )
        y_true = [int(data["true_grades"][i]) for i in test_idx]
        k = int(cfg.conformal.K)
        y_pred: list[int] = []
        lowers: list[int] = []
        uppers: list[int] = []
        grades_k_all: list[list[int]] = []
        for a, i in zip(pred_areas, test_idx):
            gk = self._k_grades(float(a), params, int(i), k)
            yh = point_grade_from_samples(gk)
            l, u = quantile_interval_from_samples(gk, float(calib["lambda_hat"]), yh)
            y_pred.append(yh)
            lowers.append(l)
            uppers.append(u)
            grades_k_all.append(gk)
        losses = indicator_weight_losses(
            np.asarray(y_true, dtype=float),
            np.asarray(lowers, dtype=float),
            np.asarray(uppers, dtype=float),
            float(cfg.conformal.beta),
        )
        coverage = float(np.mean([l <= yt <= u for yt, l, u in zip(y_true, lowers, uppers)]))

        # tiny synthetic masks for detection metrics (CPU only)
        H = W = 16
        true_masks = []
        pred_masks = []
        for idx, (a_true, a_pred, i) in enumerate(zip(data["areas"][test_idx], pred_areas, test_idx)):
            n_true = int(round(np.clip(a_true / 100.0, 0, 1) * H * W))
            n_pred = int(round(np.clip(a_pred / 100.0, 0, 1) * H * W))
            # deterministic pixel ordering shifted by sample index
            order = np.random.default_rng(int(cfg.seed) * 13 + int(i)).permutation(H * W)
            tm = np.zeros(H * W, dtype=np.uint8)
            pm = np.zeros(H * W, dtype=np.uint8)
            tm[order[:n_true]] = 1
            pm[order[:n_pred]] = 1
            true_masks.append(tm.reshape(H, W))
            pred_masks.append(pm.reshape(H, W))
        tm_all = np.concatenate([m.ravel() for m in true_masks])
        pm_all = np.concatenate([m.ravel() for m in pred_masks])
        precision, recall = pixel_precision_recall(pm_all, tm_all)
        detection = {
            "miou": miou(pm_all, tm_all),
            "dice": dice(pm_all, tm_all),
            "pixel_precision": precision,
            "pixel_recall": recall,
        }
        grading = grading_metrics(y_true, y_pred)
        flags = [is_boundary_adjacent(float(a)) for a in data["areas"][test_idx]]
        g_boundary = boundary_split(y_true, y_pred, flags)

        predictions = []
        for j, i in enumerate(test_idx):
            predictions.append(
                {
                    "sample_id": f"syn_{i}",
                    "group_id": data["groups"][i],
                    "y_true": y_true[j],
                    "y_pred": y_pred[j],
                    "area_true_pct": float(data["areas"][i]),
                    "area_pred_pct": float(pred_areas[j]),
                    "grades_k": grades_k_all[j],
                    "lower": int(lowers[j]),
                    "upper": int(uppers[j]),
                    "boundary_flagged": bool(flags[j]),
                    "true_mask": true_masks[j].ravel().astype(int).tolist(),
                    "pred_mask": pred_masks[j].ravel().astype(int).tolist(),
                    "seed_count": 1,
                    "shift": cfg.shift,
                }
            )
        self.store.put_bytes(
            f"{self.run_dir}/predictions.jsonl",
            "\n".join(json.dumps(p, sort_keys=True) for p in predictions).encode("utf-8"),
        )

        metrics = {
            "run_id": self.run_id,
            "model": cfg.model,
            "dataset": cfg.dataset,
            "seed": int(cfg.seed),
            "seed_count": 1,
            "track": "A",
            "stage": "test",
            "status": "completed",
            "shift": cfg.shift,
            "n_test": len(test_idx),
            "n_test_groups": len({data["groups"][i] for i in test_idx}),
            "detection": detection,
            "grading": grading,
            "grading_boundary_split": g_boundary,
            "model_meta": self.model.describe(),
            "resolution_protocol": state.get("resolution_protocol", self.resolution_info),
            "tuning": state.get("tuning"),
            "feature_cache": data.get("feature_cache"),
            "amp_parity": amp_parity,
            "conformal": {
                "alpha": float(cfg.conformal.alpha),
                "beta": float(cfg.conformal.beta),
                "lambda_hat": float(calib["lambda_hat"]),
                "empirical_risk": float(losses.mean()),
                "coverage": coverage,
                "per_grade_risk": calib["per_grade_risk"],
                "per_condition_risk": calib.get("per_condition_risk", {}),
                "marginal_risk": calib.get("marginal_risk"),
                "per_grade_risk_vs_alpha": calib.get("per_grade_risk_vs_alpha", {}),
                "per_condition_risk_vs_alpha": calib.get("per_condition_risk_vs_alpha", {}),
                "loss": cfg.conformal.loss,
                "loss_marker": cfg.conformal.loss_marker,
            },
            "calibration": calib,
            "provenance": _provenance_dict(),
        }
        state["metrics"] = metrics
        state["status"] = "completed"
        state["stage"] = "eval"
        self.store.put_json(f"{self.run_dir}/metrics.json", metrics)
        self._write_state(state)
        return metrics

    def resume(self) -> dict[str, Any]:
        return self.run()

    @classmethod
    def from_store(
        cls,
        store: ArtifactStore,
        run_id: str,
        *,
        interrupt_at_step: int | None = None,
    ) -> "Runner":
        cfg_data = store.get_json(f"runs/{run_id}/config.json")
        cfg = RunConfig.model_validate(cfg_data)
        return cls(cfg, store, run_id=run_id, interrupt_at_step=interrupt_at_step)


def _provenance_dict() -> dict[str, Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = iso_ri(0.0)
    return res.provenance.to_dict()
