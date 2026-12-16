import json
from pathlib import Path

import numpy as np
import pytest

from cgl.cli import main as cli_main
from cgl.metrics.agreement import fleiss_kappa, krippendorff_alpha, pairwise_qwk
from cgl.metrics.bootstrap import percentile_interval
from cgl.metrics.detection import detection_metrics, fnr_at_fpr
from cgl.metrics.grading import (
    boundary_adjacent_flags,
    boundary_adjacent_split,
    boundary_split,
    grading_metrics,
    mae,
    qwk,
)
from cgl.metrics.rank import (
    BareRankResultError,
    assert_rq1_result_complete,
    bootstrap_rank_ci,
    format_rq1_result,
    group_bootstrap_rank_ci,
    rq1_analysis,
    seeded_null_experiment,
)
from cgl.report.recompute import recompute_run_metrics
from cgl.report.summary import render_summary
from cgl.report.tables import build_report, negative_results
from cgl.report.track_separation import assert_track_b_only
from cgl.run.artifact_store import LocalArtifactStore
from cgl.run.config import RunConfig
from cgl.run.runner import Runner


def test_detection_metrics_and_fnr_at_fpr():
    gt = np.array([[1, 1, 0, 0], [1, 0, 0, 0]], dtype=np.uint8)
    pred = np.array([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=np.uint8)
    m = detection_metrics(pred, gt)
    assert m["miou"] == pytest.approx(0.75)
    assert m["dice"] == pytest.approx(0.8)
    assert m["pixel_precision"] == pytest.approx(1.0)
    assert m["pixel_recall"] == pytest.approx(2 / 3)

    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.05, 0.1, 0.2, 0.3, 0.9, 0.8, 0.7, 0.6])
    fnrs = fnr_at_fpr(scores, labels, target_fprs=(0.01, 0.05))
    assert set(fnrs) == {0.01, 0.05}
    assert all(0.0 <= v <= 1.0 for v in fnrs.values())
    # Perfect separation achieves zero FNR at either target FPR.
    assert fnrs[0.01] == 0.0 and fnrs[0.05] == 0.0
    # Higher allowed FPR cannot increase FNR.
    assert fnrs[0.05] <= fnrs[0.01]


def test_grading_metrics_and_boundary_split():
    y_true = [0, 1, 2, 3]
    y_pred = [0, 2, 2, 1]
    assert mae(y_true, y_pred) == pytest.approx(0.75)
    g = grading_metrics(y_true, y_pred)
    assert g["within_1"] == pytest.approx(0.75)
    assert g["under_grading_rate"] == pytest.approx(0.25)
    assert g["severe_miss_rate"] == pytest.approx(0.25)
    assert -1.0 <= g["qwk"] <= 1.0
    assert qwk([0, 1, 2, 3], [0, 1, 2, 3]) == pytest.approx(1.0)

    split = boundary_split(y_true, y_pred, [False, True, False, True])
    assert split["including_boundary"]["n"] == 4
    assert split["including_boundary"]["mae"] == pytest.approx(0.75)
    assert split["excluding_boundary"]["n"] == 2
    assert split["excluding_boundary"]["mae"] == pytest.approx(0.0)
    assert split["boundary_only"]["n"] == 2
    assert split["boundary_only"]["mae"] == pytest.approx(1.5)

    flags = boundary_adjacent_flags([0.0, 0.05, 0.5, 1.0, 8.0, 40.0])
    assert flags[1] is True  # close to 0.05 threshold
    assert flags[4] is True  # close to 8 % threshold
    split2 = boundary_adjacent_split(y_true, y_pred, [0.0, 0.5, 8.0, 40.0])
    assert "excluding_boundary" in split2 and "boundary_only" in split2


def test_agreement_metrics_known_cases():
    perfect = np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]])
    assert fleiss_kappa(perfect) == pytest.approx(1.0)
    assert krippendorff_alpha(perfect, level="ordinal") == pytest.approx(1.0)
    assert krippendorff_alpha(perfect, level="nominal") == pytest.approx(1.0)
    assert all(v == pytest.approx(1.0) for v in pairwise_qwk(perfect).values())

    disagree = np.array([[1, 1, 2], [2, 2, 3], [3, 3, 4], [4, 4, 1]])
    assert fleiss_kappa(disagree) < 1.0
    assert krippendorff_alpha(disagree, level="ordinal") < 1.0
    assert pairwise_qwk(disagree)


def test_rank_bootstrap_null_and_rq1_refuses_bare_rho():
    lo, hi = percentile_interval([0.0, 1.0, 2.0, 3.0, 4.0])
    assert lo <= hi
    ci = bootstrap_rank_ci([0.1, 0.2, 0.3, 0.4, 0.5], [0.9, 0.8, 0.7, 0.6, 0.5], B=200, seed=1)
    assert ci["spearman"] == pytest.approx(-1.0)
    assert ci["spearman_ci"]["low"] <= ci["spearman"] <= ci["spearman_ci"]["high"]
    assert ci["kendall_ci"]["low"] <= ci["kendall"] <= ci["kendall_ci"]["high"]

    # Seeded null experiment: identical-quality models show rho near zero.
    null = seeded_null_experiment(12, seed=0, B=500)
    assert abs(null["spearman"]) < 0.05
    assert null["spearman_ci"]["low"] <= 0.0 <= null["spearman_ci"]["high"]
    assert null["null_experiment"] is True
    assert len(null["leave_one_model_out"]) == 12

    rq1 = rq1_analysis(
        ["m1", "m2", "m3", "m4"],
        [0.1, 0.4, 0.6, 0.9],
        [0.9, 0.6, 0.4, 0.1],
        B=300,
        seed=3,
    )
    assert rq1["spearman"] == pytest.approx(-1.0)
    assert rq1["spearman_ci"]["B"] == 300
    assert len(rq1["leave_one_model_out"]) == 4
    assert "Spearman rho=-1.000" in format_rq1_result(rq1)
    with pytest.raises(BareRankResultError):
        format_rq1_result({"spearman": 0.9})
    with pytest.raises(BareRankResultError):
        assert_rq1_result_complete({"spearman": 0.9, "kendall": 0.8})


def test_group_bootstrap_rank_ci_resamples_groups():
    grouped = {}
    for mi, name in enumerate(["m1", "m2", "m3", "m4"]):
        rows = []
        for g in range(6):
            rows.append(
                {
                    "group_id": f"g{g}",
                    "detection": {"miou": 0.2 + 0.15 * mi + 0.01 * g},
                    "grading": {"mae": 0.9 - 0.15 * mi + 0.005 * (g % 3)},
                }
            )
        grouped[name] = rows
    out = group_bootstrap_rank_ci(grouped, B=100, seed=2)
    assert out["spearman_ci"]["method"] == "group_bootstrap"
    assert out["spearman_ci"]["n_groups"] == 6
    assert out["kendall_ci"]["B"] == 100


def test_predictions_persist_and_metrics_recompute_without_inference(tmp_path):
    cfg = RunConfig(
        run_id="m5-recompute",
        experiment="m5",
        dataset="vt",
        model="frozen_dinov2_vit_s14_linear",
        seed=5,
        resolution=64,
        estimated_vram_gb=2.0,
        tuning_budget={"trials": 1, "epochs": 1},
        conformal={"alpha": 0.1, "beta": 1.0, "K": 5, "loss": "indicator"},
        final=True,
    )
    store = LocalArtifactStore(tmp_path / "store")
    metrics = Runner(cfg, store, run_id="m5-recompute").run()
    assert store.exists("runs/m5-recompute/predictions.jsonl")
    rows = [
        json.loads(line)
        for line in store.get_bytes("runs/m5-recompute/predictions.jsonl").decode().splitlines()
        if line
    ]
    assert rows and "true_mask" in rows[0] and "pred_mask" in rows[0]
    recomputed = recompute_run_metrics(store, "m5-recompute")
    assert recomputed["grading"] == pytest.approx(metrics["grading"])
    assert recomputed["detection"] == pytest.approx(metrics["detection"])
    assert recomputed["conformal"]["empirical_risk"] == pytest.approx(
        metrics["conformal"]["empirical_risk"]
    )
    assert recomputed["n_test_groups"] == metrics["n_test_groups"]


def _report_record(run_id="r1", model="m1", miou=0.5, mae_value=0.5, risk=0.02, seed=0):
    return {
        "run_id": run_id,
        "seed_count": 1,
        "track": "A",
        "model": model,
        "dataset": "vt",
        "seed": seed,
        "shift": "none",
        "n_test_groups": 12,
        "detection": {"miou": miou, "dice": 0.7, "pixel_precision": 0.7, "pixel_recall": 0.7},
        "grading": {
            "mae": mae_value,
            "qwk": 0.8,
            "within_1": 0.9,
            "under_grading_rate": 0.05,
            "severe_miss_rate": 0.01,
        },
        "grading_boundary_split": {
            "all": {"n": 20, "mae": mae_value, "within_1": 0.9},
            "including_boundary": {"n": 20, "mae": mae_value, "within_1": 0.9},
            "excluding_boundary": {"n": 16, "mae": mae_value - 0.1, "within_1": 0.95},
            "boundary_only": {"n": 4, "mae": mae_value + 0.2, "within_1": 0.75},
            "boundary_fraction": 0.2,
        },
        "conformal": {
            "alpha": 0.05,
            "beta": 1.0,
            "lambda_hat": 0.9,
            "empirical_risk": risk,
            "coverage": 1.0 - risk,
            "loss": "indicator",
            "loss_marker": "probability_calibrated",
            "per_grade_risk": {"0": 0.0, "3": risk},
        },
        "provenance": {
            "standard": "ISO 4628-3",
            "edition": "provisional",
            "table": "Table 1",
            "method": "Method 1",
            "values_hash": "abc123",
        },
    }


def test_report_emits_six_tables_companion_and_failed_summary(tmp_path):
    root = tmp_path / "artifacts"
    store = LocalArtifactStore(root)
    rec = _report_record()
    rec["hypothesis_results"] = [{"hypothesis": "H1", "supported": False}]
    rec["conformal"]["empirical_risk"] = 0.25  # intentionally exceeds alpha -> FAILED
    store.put_json("runs/r1/metrics.json", rec)
    store.put_json(
        "runs/r1/config.json",
        {
            "dataset": "vt",
            "model": "frozen_dinov2_vit_s14_linear",
            "acknowledge_provisional": True,
        },
    )
    out = tmp_path / "report" / "report.json"
    code = cli_main(
        ["report", "--runs", "r1", "--artifact-root", str(root), "--out", str(out)]
    )
    assert code == 0
    assert out.exists()
    report = json.loads(out.read_text(encoding="utf-8"))
    tables = report["track_a"]["tables"]
    assert set(tables) == {
        "baseline",
        "grading",
        "metric_rank_correlation",
        "per_shift",
        "conformal_risk",
        "provenance_ledger",
    }
    companion = json.loads((out.parent / "companion.json").read_text(encoding="utf-8"))
    assert set(companion["cells"]) == set(tables)
    for name, cells in companion["cells"].items():
        assert cells, name
        for cell in cells:
            assert "run_id" in cell and "seed_count" in cell
    summary = (out.parent / "summary.txt").read_text(encoding="utf-8")
    assert "FAILED" in summary
    assert "conformal_risk_exceeded_alpha" in summary
    assert "hypothesis_unsupported" in summary
    assert "Track B disclaimer" in summary
    assert report["track_b"]["disclaimer"] in summary
    assert_track_b_only(report["track_b"]["rows"])
    assert (out.parent / "tables" / "provenance_ledger.json").exists()


def test_negative_results_auto_generate_missing_matrix_cells():
    rec = _report_record(run_id="r1", model="m1", seed=0)
    spec = {"models": ["m1", "m2"], "datasets": ["vt"], "shifts": ["none"], "seeds": [0]}
    neg = negative_results([rec], spec)
    missing = [n for n in neg if n["kind"] == "matrix_cell_missing"]
    assert len(missing) == 1
    assert missing[0]["model"] == "m2"
    report = build_report([rec], matrix_spec=spec, B=50)
    text = render_summary(report)
    assert "FAILED" in text and "matrix_cell_missing" in text
