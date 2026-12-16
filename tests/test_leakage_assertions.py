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


def test_mavecodd_loader_is_qualitative_only_and_refuses_metric_mode(tmp_path):
    from cgl.data.loaders.mavecodd import load_mavecodd

    (tmp_path / "site1").mkdir()
    (tmp_path / "site1" / "hull.png").write_bytes(b"fixture")
    samples = load_mavecodd(tmp_path)
    assert len(samples) == 1
    assert samples[0].meta["qualitative_only"] is True
    assert samples[0].meta["metric_eligible"] is False
    assert samples[0].mask is None
    assert samples[0].labels == {}
    with pytest.raises(QualitativeOnlyError):
        load_mavecodd(tmp_path, for_metric_table=True)
    with pytest.raises(QualitativeOnlyError):
        load_mavecodd(tmp_path, qualitative_only=False)
    from cgl.report.tables import build_report

    with pytest.raises(QualitativeOnlyError):
        build_report([{"run_id": "q", "track": "A", "dataset": "mavecodd"}])


def test_zhoushan_refuses_augmented_in_eval_and_calibration(tmp_path):
    (tmp_path / "coupon01.png").write_bytes(b"orig")
    (tmp_path / "coupon01_aug1.png").write_bytes(b"aug")
    with pytest.raises(ValueError, match="calibration"):
        ZhoushanLoader(tmp_path, allow_augmented=True, context="calibration")
    with pytest.raises(ValueError, match="eval"):
        zhoushan_load(tmp_path, allow_augmented=True, context="eval")
    aug = ZhoushanLoader(tmp_path, allow_augmented=True, context="train").load()
    assert len(aug) == 2
    orig = ZhoushanLoader(tmp_path).load()
    assert len(orig) == 1 and orig[0].meta["augmented"] is False


def test_registry_fields_and_vt_label_standard_enforced():
    import json as _json
    from dataclasses import replace

    from cgl.data.registry import (
        REGISTRY,
        VT_LABEL_STANDARD,
        RegistryError,
        validate_registry,
    )

    validate_registry()
    assert VT_LABEL_STANDARD == "AASHTO/BIRM"
    for e in REGISTRY.values():
        for field_name in (
            "licence",
            "image_count",
            "annotation_type",
            "label_standard",
            "known_leakage_risk",
            "download_url",
        ):
            assert getattr(e, field_name), f"{e.id} missing {field_name}"
        assert "sha256" in e.to_dict()
    vt = REGISTRY["vt"]
    assert vt.label_standard == "AASHTO/BIRM"
    assert "ISO" not in vt.label_standard.upper()
    assert vt.doi == "10.7294/16624663"
    zh = _json.dumps(REGISTRY["zhoushan"].to_dict())
    assert "10.3390/jmse12071090" in zh
    assert "10.3390/jmse13101842" in zh
    assert REGISTRY["mavecodd"].doi == "10.17632/ry392rp8cj.1"
    assert REGISTRY["mavecodd"].qualitative_only is True
    with pytest.raises(RegistryError):
        replace(vt, label_standard="ISO 4628-3")


def test_group_id_resolution_order_and_logged_hash_fallback(caplog):
    from cgl.splits.group_split import resolve_group_id

    img = _unique_image(42)
    s = Sample(image=img, group_id="explicit-g", dataset_id="vt", meta={"source_report": "R1"})
    assert resolve_group_id(s) == "explicit-g"
    s = Sample(image=img, group_id="", dataset_id="vt", meta={"source_report": "R1"})
    assert resolve_group_id(s) == "R1"
    s = Sample(image=img, group_id="", dataset_id="vt", meta={"detail_id": "D1"})
    assert resolve_group_id(s) == "D1"
    s = Sample(image=img, group_id="", dataset_id="vt", meta={"panel_id": "P1"})
    assert resolve_group_id(s) == "P1"
    s = Sample(image=img, group_id="", dataset_id="vt", meta={"coating_id": "C1"})
    assert resolve_group_id(s) == "C1"
    with caplog.at_level("WARNING"):
        s = Sample(image=img, group_id="", dataset_id="vt", sample_id="fallback-1")
        gid = resolve_group_id(s)
    assert gid.startswith("hash:")
    assert "image hash" in caplog.text.lower()
    assert s.meta["group_id_resolution"] == "image_hash"


def test_all_loaders_raise_dataset_not_available_with_path_and_instructions(tmp_path):
    from cgl.data import DatasetNotAvailable
    from cgl.data.loaders.icd4 import load_icd4
    from cgl.data.loaders.vt import load_vt
    from cgl.data.loaders.mavecodd import load_mavecodd
    from cgl.data.loaders.zhoushan import load_zhoushan

    missing = tmp_path / "not-downloaded"
    cases = (
        (load_vt, "vt"),
        (load_zhoushan, "zhoushan"),
        (load_icd4, "icd4"),
        (load_mavecodd, "mavecodd"),
    )
    for loader, dataset_id in cases:
        with pytest.raises(DatasetNotAvailable) as excinfo:
            loader(missing)
        msg = str(excinfo.value)
        assert dataset_id in msg
        assert str(missing) in msg
        assert "Expected path" in msg
        assert "Download URL" in msg
        assert "Download instructions" in msg


def _tiny_vt_fixture(root):
    import csv

    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in range(3):
        for d in range(2):
            report = f"R{r + 1}"
            detail = f"D{d + 1}"
            folder = root / report / detail
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(2):
                name = f"img{i}.png"
                (folder / name).write_bytes(b"hand-written-test-fixture")
                rows.append(
                    {
                        "image": f"{report}/{detail}/{name}",
                        "source_report": report,
                        "detail_id": detail,
                        "condition": ("good", "fair", "poor", "severe")[i],
                    }
                )
    with open(root / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "source_report", "detail_id", "condition"])
        writer.writeheader()
        writer.writerows(rows)
    return 6


def test_vt_resplit_by_structural_detail_and_effective_n_is_groups(tmp_path):
    import json as _json

    from cgl.data.loaders.vt import load_vt
    from cgl.splits.group_split import load_manifest

    n_groups = _tiny_vt_fixture(tmp_path / "vt")
    samples = load_vt(tmp_path / "vt")
    assert len(samples) == 12
    assert all(s.label_standard == "AASHTO/BIRM" for s in samples)
    assert all("ISO" not in s.label_standard.upper() for s in samples)
    assert {s.group_id for s in samples} == {
        "R1/D1",
        "R1/D2",
        "R2/D1",
        "R2/D2",
        "R3/D1",
        "R3/D2",
    }
    manifest = make_group_split(
        samples,
        seed=0,
        dataset_id="vt",
        notes=["SPLIT CORRECTION: published 396/44 split is random; re-split by structural detail"],
    )
    run_leakage_suite(manifest, samples)
    assert manifest.effective_n == n_groups
    assert sum(manifest.effective_n_by_split.values()) == n_groups
    assert sum(len(manifest.groups(s)) for s in ("train", "calibration", "test")) == n_groups
    out = tmp_path / "manifest.json"
    manifest.write(out)
    raw = _json.loads(out.read_text(encoding="utf-8"))
    assert raw["effective_n"] == n_groups
    assert raw["effective_n_unit"] == "group"
    assert raw["splits"]["train"]["n_groups"] == len(raw["splits"]["train"]["groups"])
    assert raw["effective_n"] != len(raw["splits"]["train"]["images"]) + len(
        raw["splits"]["calibration"]["images"]
    ) + len(raw["splits"]["test"]["images"]) or n_groups == 12
    loaded = load_manifest(out)
    assert loaded.effective_n == n_groups
    # Immutable: same content is idempotent; different content raises loudly.
    assert manifest.write(out) == out
    other = make_group_split(samples, seed=999, dataset_id="vt")
    with pytest.raises(FileExistsError):
        other.write(out)


def test_cgl_splits_make_produces_manifest_from_fixture_config(tmp_path):
    import json as _json

    import yaml

    from cgl.cli import main

    data_root = tmp_path / "vt"
    _tiny_vt_fixture(data_root)
    manifest_path = tmp_path / "out" / "vt_manifest.json"
    cfg_path = tmp_path / "vt.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "dataset": "vt",
                "data_root": str(data_root),
                "split_manifest": str(manifest_path),
                "seed": 3,
            }
        ),
        encoding="utf-8",
    )
    assert main(["splits", "make", "--config", str(cfg_path)]) == 0
    raw = _json.loads(manifest_path.read_text(encoding="utf-8"))
    assert raw["effective_n"] == 6
    assert raw["effective_n_unit"] == "group"
    assert any("random" in n.lower() for n in raw["notes"])


def test_shipped_vt_config_fails_cleanly_when_data_missing(capsys):
    from cgl.cli import main

    code = main(["splits", "make", "--config", "configs/vt.yaml"])
    captured = capsys.readouterr()
    assert code == 1
    assert "DatasetNotAvailable" in captured.err
    assert "Expected path" in captured.err
    assert "Download" in captured.err


def test_datasheet_generator_includes_required_fields(tmp_path):
    from cgl.data.registry import write_datasheet

    out = write_datasheet("vt", tmp_path / "vt" / "datasheet.md")
    text = out.read_text(encoding="utf-8")
    for expected in (
        "AASHTO/BIRM",
        "licence",
        "image_count",
        "annotation_type",
        "known_leakage_risk",
        "download_url",
        "sha256",
        "croissant:",
    ):
        assert expected in text


def test_training_reads_split_manifest_only(tmp_path):
    import json as _json

    from cgl.run.artifact_store import LocalArtifactStore
    from cgl.run.config import RunConfig
    from cgl.run.runner import Runner

    samples = []
    for g in range(10):
        for i in range(3):
            samples.append(
                Sample(
                    image=_unique_image(g * 10 + i),
                    group_id=f"manifest-group-{g:02d}",
                    dataset_id="vt",
                    sample_id=f"manifest_{g:02d}_{i}.png",
                )
            )
    manifest = make_group_split(samples, seed=0, dataset_id="vt")
    manifest_path = tmp_path / "vt_manifest.json"
    manifest.write(manifest_path)
    cfg = RunConfig(
        run_id="manifest-run",
        dataset="vt",
        split_manifest=str(manifest_path),
        model="frozen_dinov2_vit_s14_linear",
        seed=2,
        resolution=64,
        estimated_vram_gb=2.0,
        tuning_budget={"trials": 1, "epochs": 1},
        conformal={"alpha": 0.5, "beta": 1.0, "K": 5, "loss": "indicator"},
        final=True,
    )
    store = LocalArtifactStore(tmp_path / "artifacts")
    metrics = Runner(cfg, store, run_id="manifest-run").run()
    assert metrics["status"] == "completed"
    assert metrics["n_test_groups"] == len(manifest.groups("test"))
    assert metrics["n_test"] == len(manifest.images("test"))
    run_manifest = _json.loads(
        store.get_bytes("runs/manifest-run/manifest.json").decode("utf-8")
    )
    assert run_manifest["manifest_hash"] == manifest.hash()
    assert run_manifest["split_manifest"] == str(manifest_path)
