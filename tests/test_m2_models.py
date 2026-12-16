from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from cgl.models import (
    DeepLabSegmenter,
    EqualBudgetTuner,
    FeatureCache,
    FrozenDINOv2LinearSegmenter,
    FrozenDINOv2UperNetSegmenter,
    FrozenFoundationSegmenter,
    PatchCoreSegmenter,
    Segmenter,
    YOLOSegSegmenter,
    amp_parity_check,
    assert_no_test_time_shrinking,
    assert_resolution_equal,
    build_model,
    enforce_equal_budget,
    precompute_frozen_features,
)
from cgl.models.resolution import ResolutionProtocolError, scan_for_test_time_shrinking
from cgl.run.artifact_store import LocalArtifactStore
from cgl.run.config import RunConfig, load_config
from cgl.run.runner import Runner


def _image(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.random((24, 24)) * 255).astype(np.float32)


def test_segmenter_interface_all_models_predict_batch_and_probs():
    model_names = [
        "frozen_dinov2_vit_s14_linear",
        "frozen_dinov2_vit_s14_upernet",
        "frozen_dinov2_vit_b14_linear",
        "frozen_dinov2_vit_b14_upernet",
        "yolov8s-seg",
        "yolov8m-seg",
        "deeplabv3plus_resnet50",
        "patchcore_wide_resnet50_2",
    ]
    images = [_image(1), _image(2)]
    for name in model_names:
        model = build_model(name, resolution=512)
        assert isinstance(model, Segmenter)
        assert model.resolution == 512
        pred = model.predict(images[0])
        assert pred.shape == images[0].shape
        batch = model.predict_batch(images)
        assert len(batch) == 2 and batch[0].shape == images[0].shape
        probs = model.probs(images[0])
        assert probs.shape == images[0].shape
        assert float(probs.min()) >= 0.0 and float(probs.max()) <= 1.0
        assert model.describe()["resolution"] == 512


def test_frozen_dinov2_linear_and_upernet_are_must_beat():
    assert FrozenFoundationSegmenter.must_beat is True
    assert FrozenDINOv2LinearSegmenter.must_beat is True
    assert FrozenDINOv2UperNetSegmenter.must_beat is True
    lin = build_model("frozen_dinov2_vit_s14_linear")
    uper = build_model("frozen_dinov2_vit_s14_upernet")
    assert lin.must_beat is True and uper.must_beat is True
    assert lin.frozen_backbone is True and uper.frozen_backbone is True
    assert YOLOSegSegmenter.must_beat is False
    assert DeepLabSegmenter.must_beat is False
    assert PatchCoreSegmenter.must_beat is False


def test_patchcore_exposes_anomaly_map_and_image_score():
    model = PatchCoreSegmenter(resolution=512)
    img = _image(5)
    amap = model.anomaly_score_map(img)
    assert amap.shape == img.shape
    assert np.allclose(amap, model.anomaly_map(img))
    score = model.image_score(img)
    assert 0.0 <= score <= 1.0
    assert score == pytest.approx(float(amap.max()))
    assert model.image_anomaly_score(img) == pytest.approx(score)
    fitted = model.fit([img, _image(6)])
    assert fitted.memory_bank is not None
    assert fitted.memory_bank.shape[0] == 2


def test_feature_cache_key_is_content_addressed_and_shared_across_seed_and_head(tmp_path):
    content = np.asarray([1.0, 2.0, 3.0], dtype=np.float32)
    key_a = FeatureCache.make_key(
        backbone="dinov2_vit_s14",
        resolution=512,
        dataset_id="vt",
        sample_id="s1",
        content_hash=FeatureCache.content_hash(content),
        head="linear",
        seed=0,
    )
    key_b = FeatureCache.make_key(
        backbone="dinov2_vit_s14",
        resolution=512,
        dataset_id="vt",
        sample_id="s1",
        content_hash=FeatureCache.content_hash(content),
        head="upernet",
        seed=99,
    )
    key_other_res = FeatureCache.make_key(
        backbone="dinov2_vit_s14",
        resolution=256,
        dataset_id="vt",
        sample_id="s1",
        content_hash=FeatureCache.content_hash(content),
    )
    assert key_a == key_b  # reused across heads and seeds
    assert key_a != key_other_res

    cache = FeatureCache(tmp_path / "cache")
    calls = {"n": 0}

    def extract(_=None):
        calls["n"] += 1
        return np.arange(4, dtype=np.float32)

    class _S:
        sample_id = "s1"
        image = content

    out1 = precompute_frozen_features(
        cache,
        [_S()],
        backbone="dinov2_vit_s14",
        resolution=512,
        dataset_id="vt",
        extract_fn=extract,
    )
    assert calls["n"] == 1
    assert cache.exists(key_a)
    # A second cache object on the same root reads the same content-addressed entry.
    cache2 = FeatureCache(tmp_path / "cache")
    out2 = precompute_frozen_features(
        cache2,
        [_S()],
        backbone="dinov2_vit_s14",
        resolution=512,
        dataset_id="vt",
        extract_fn=extract,
    )
    assert calls["n"] == 1
    assert np.array_equal(out1["s1"], out2["s1"])
    assert cache2.hits >= 1


def test_equal_budget_tuner_same_trials_and_epoch_cap_per_model():
    budget = {"trials": 4, "epochs": 2}
    models = [
        build_model("frozen_dinov2_vit_s14_linear"),
        build_model("yolov8s-seg"),
        build_model("deeplabv3plus_resnet50"),
    ]
    tuner = EqualBudgetTuner(budget, seed=3)
    results = [tuner.tune(m) for m in models]
    budgets = []
    for res in results:
        assert res["budget"] == {"trials": 4, "epochs": 2}
        assert res["n_trials"] == 4
        assert res["epoch_cap"] == 2
        assert len(res["trials"]) == 4
        for trial in res["trials"]:
            assert len(trial["history"]) == 2
        assert "selected" in res
        budgets.append(res["budget"])
    enforce_equal_budget(budgets, budget)
    # Same seed is deterministic.
    assert EqualBudgetTuner(budget, seed=3).tune(models[0]) == results[0]
    # Per-model tuning space includes LR and schedule for trained models.
    for m in models:
        sel = EqualBudgetTuner(budget, seed=3).tune(m)["selected"]
        assert "lr" in sel and "schedule" in sel


def test_resolution_protocol_and_no_test_time_shrinking():
    assert assert_resolution_equal(512, 512) == 512
    assert assert_resolution_equal(512, None) == 512
    with pytest.raises(ResolutionProtocolError):
        assert_resolution_equal(512, 256)
    with pytest.raises(ValidationError, match="eval_resolution"):
        RunConfig(resolution=512, eval_resolution=256, estimated_vram_gb=1.0)
    root = Path(__file__).resolve().parents[1] / "cgl"
    assert scan_for_test_time_shrinking(root) == []
    assert_no_test_time_shrinking(root)


def test_amp_parity_returns_measured_delta():
    model = build_model("frozen_dinov2_vit_s14_linear", resolution=512)
    result = amp_parity_check(model, [_image(11), _image(12)])
    for key in (
        "max_prob_diff",
        "max_abs_prob_diff",
        "mean_prob_diff",
        "metric_delta",
        "metric_delta_detail",
        "passed",
    ):
        assert key in result
    assert result["max_prob_diff"] >= 0.0
    assert result["metric_delta"] >= 0.0
    assert result["n_images"] == 2


def _tiny_cfg(**over):
    kwargs = dict(
        dataset="vt",
        model="frozen_dinov2_vit_s14_linear",
        resolution=64,
        eval_resolution=64,
        estimated_vram_gb=2.0,
        cpu_subset=20,
        tuning_budget={"trials": 2, "epochs": 1},
        conformal={"alpha": 0.5, "beta": 1.0, "K": 5, "loss": "indicator"},
        final=True,
        artifact_store={"backend": "local", "root": "unused"},
    )
    kwargs.update(over)
    return RunConfig(**kwargs)


def test_runner_seed_determinism_and_difference_and_amp_logged(tmp_path):
    store_root = tmp_path / "artifacts"
    cfg_a = _tiny_cfg(seed=1, run_id="seed1a")
    cfg_b = _tiny_cfg(seed=1, run_id="seed1b")
    cfg_c = _tiny_cfg(seed=2, run_id="seed2")

    m1a = Runner(cfg_a, LocalArtifactStore(store_root)).run()
    m1b = Runner(cfg_b, LocalArtifactStore(store_root)).run()
    m2 = Runner(cfg_c, LocalArtifactStore(store_root)).run()

    for key in ("detection", "grading", "grading_boundary_split", "conformal", "calibration"):
        assert m1a[key] == m1b[key]
    assert m1a["detection"] != m2["detection"] or m1a["conformal"] != m2["conformal"]

    assert m1a["resolution_protocol"]["equal"] is True
    assert m1a["resolution_protocol"]["train_resolution"] == 64
    assert m1a["resolution_protocol"]["eval_resolution"] == 64
    assert m1a["amp_parity"]["max_prob_diff"] >= 0.0
    assert "metric_delta" in m1a["amp_parity"]
    assert m1a["tuning"]["budget"] == {"trials": 2, "epochs": 1}
    assert (store_root / "runs" / "seed1a" / "amp_parity.json").exists()
    run_manifest = json.loads(
        (store_root / "runs" / "seed1a" / "manifest.json").read_text(encoding="utf-8")
    )
    assert run_manifest["tuning_budget"] == {"trials": 2, "epochs": 1}
    assert run_manifest["resolution_protocol"]["eval_resolution"] == 64
    # Feature cache was reused across runs with the same dataset/backbone/resolution.
    assert m2["feature_cache"]["hits"] > 0


def test_shipped_dinov2_linear_vt_config():
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs" / "dinov2_linear_vt.yaml")
    assert cfg.model == "frozen_dinov2_vit_s14_linear"
    assert cfg.resolution == 512
    assert cfg.eval_resolution == 512
    assert cfg.cpu_subset is not None and cfg.cpu_subset >= 3
    assert cfg.final is True
    model = build_model(cfg.model, resolution=cfg.resolution)
    assert model.must_beat is True
    assert model.resolution == cfg.resolution
