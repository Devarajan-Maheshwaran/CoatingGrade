import numpy as np
import pytest

from cgl.data.loaders.zhoushan import ZhoushanLoader, load as zhoushan_load
from cgl.data.registry import QualitativeOnlyError, assert_metric_eligible
from cgl.data.sample import Sample
from cgl.splits.assertions import (
    LeakageError,
    assert_no_augmented_variants,
    assert_no_group_overlap,
    assert_no_phash_duplicates,
    run_leakage_suite,
)
from cgl.splits.group_split import SplitManifest, make_group_split


def _unique_image(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.random((32, 32)) * 255).astype(np.uint8)


def _samples():
    samples = []
    for i in range(12):
        g = f"g{i // 2}"  # 6 groups of 2 images
        samples.append(
            Sample(
                image=_unique_image(100 + i),
                group_id=g,
                dataset_id="vt",
                sample_id=f"s{i}",
                meta={"source_report": g},
            )
        )
    return samples


def test_clean_manifest_passes_suite():
    samples = _samples()
    manifest = make_group_split(samples, seed=0)
    assert set(manifest.splits) == {"train", "calibration", "test"}
    result = run_leakage_suite(manifest, samples)
    assert result == {"group_overlap": True, "augmented_variants": True, "phash_duplicates": True}


def test_deliberately_leaked_manifest_fails_loudly():
    manifest = SplitManifest(
        dataset_id="vt",
        seed=0,
        ratios=(0.6, 0.2, 0.2),
        splits={
            "train": {"groups": ["g1"], "images": ["s1"]},
            "calibration": {"groups": ["g2"], "images": ["s2"]},
            "test": {"groups": ["g1"], "images": ["s3"]},
        },
    )
    with pytest.raises(LeakageError, match="Group overlap"):
        assert_no_group_overlap(manifest)
    with pytest.raises(LeakageError):
        run_leakage_suite(manifest)


def test_missing_required_split_fails():
    manifest = SplitManifest(
        dataset_id="vt",
        seed=0,
        ratios=(0.5, 0.5),
        splits={"train": {"groups": ["g1"], "images": ["s1"]}, "test": {"groups": ["g2"], "images": ["s2"]}},
    )
    with pytest.raises(LeakageError):
        assert_no_group_overlap(manifest)


def test_phash_near_duplicate_across_splits_fails():
    img = _unique_image(7)
    manifest = SplitManifest(
        dataset_id="vt",
        seed=0,
        ratios=(0.6, 0.2, 0.2),
        splits={
            "train": {"groups": ["g1"], "images": ["s1"]},
            "calibration": {"groups": ["g2"], "images": ["s2"]},
            "test": {"groups": ["g3"], "images": ["s3"]},
        },
    )
    samples = [
        Sample(image=img, group_id="g1", dataset_id="vt", sample_id="s1"),
        Sample(image=img.copy(), group_id="g2", dataset_id="vt", sample_id="s2"),
        Sample(image=_unique_image(8), group_id="g3", dataset_id="vt", sample_id="s3"),
    ]
    with pytest.raises(LeakageError, match="near-duplicate"):
        assert_no_phash_duplicates(manifest, samples)


def test_augmented_variant_straddling_split_fails():
    manifest = SplitManifest(
        dataset_id="zhoushan",
        seed=0,
        ratios=(0.6, 0.2, 0.2),
        splits={
            "train": {"groups": ["g1"], "images": ["s1"]},
            "calibration": {"groups": ["g2"], "images": ["s2"]},
            "test": {"groups": ["g3"], "images": ["s3"]},
        },
    )
    samples = [
        Sample(image=_unique_image(1), group_id="g1", dataset_id="zhoushan", sample_id="s1"),
        Sample(
            image=_unique_image(2),
            group_id="g2",
            dataset_id="zhoushan",
            sample_id="s2",
            meta={"augmented_of": "s1"},
        ),
        Sample(image=_unique_image(3), group_id="g3", dataset_id="zhoushan", sample_id="s3"),
    ]
    with pytest.raises(LeakageError, match="Augmented variant"):
        assert_no_augmented_variants(manifest, samples)


def test_zhoushan_defaults_to_unaugmented_and_refuses_augmented_eval(tmp_path):
    (tmp_path / "coupon01.png").write_bytes(b"orig")
    (tmp_path / "coupon01_aug1.png").write_bytes(b"aug")
    loader = ZhoushanLoader(tmp_path)
    loaded = loader.load()
    assert [s.sample_id for s in loaded] == ["coupon01.png"]
    aug_loader = ZhoushanLoader(tmp_path, allow_augmented=True, context="train")
    assert len(aug_loader.load()) == 2
    with pytest.raises(ValueError, match="eval"):
        ZhoushanLoader(tmp_path, allow_augmented=True, context="eval")
    with pytest.raises(ValueError, match="eval"):
        zhoushan_load(tmp_path, allow_augmented=True, context="eval")


def test_mavecodd_cannot_enter_metric_table():
    with pytest.raises(QualitativeOnlyError):
        assert_metric_eligible("mavecodd")
    assert_metric_eligible("vt")
    assert_metric_eligible("zhoushan")
