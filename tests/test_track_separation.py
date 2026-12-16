import json
import re
from pathlib import Path

import pandas as pd
import pytest

from cgl.report.tables import (
    TRACK_B_DISCLAIMER,
    TrackSeparationError,
    assert_track_a_clean,
    assert_tracks_separate,
    build_report,
    track_b_table,
)
from cgl.report.track_separation import (
    TRACK_SEPARATION_REQUIRED_FIELDS,
    assert_no_shared_axes,
    assert_track_a_only,
    assert_track_b_only,
    load_vendor_context,
    plot_track_axes,
)

from cgl.grade import thresholds as T


def _track_a_record():
    return {
        "run_id": "run1",
        "seed_count": 5,
        "track": "A",
        "model": "frozen_dinov2_vit_s14_upernet",
        "dataset": "vt",
        "seed": 0,
        "shift": "none",
        "n_test_groups": 12,
        "detection": {"miou": 0.55, "dice": 0.70, "pixel_precision": 0.72, "pixel_recall": 0.68},
        "grading": {
            "mae": 0.25,
            "qwk": 0.85,
            "within_1": 0.95,
            "under_grading_rate": 0.04,
            "severe_miss_rate": 0.01,
        },
        "conformal": {
            "alpha": 0.05,
            "beta": 1.0,
            "lambda_hat": 0.9,
            "empirical_risk": 0.03,
            "coverage": 0.97,
            "loss": "indicator",
            "loss_marker": "probability_calibrated",
            "per_grade_risk": {"0": 0.0, "3": 0.05},
        },
        "provenance": {
            "standard": "ISO 4628-3",
            "edition": "provisional",
            "table": "Table 1",
            "method": "Method 1",
            "values_hash": T.values_hash_iso_ri(),
        },
    }


def test_track_b_always_unreproduced_with_disclaimer():
    tb = track_b_table()
    assert tb["track"] == "B"
    assert tb["reproduced"] is False
    assert tb["disclaimer"] == TRACK_B_DISCLAIMER
    assert "Not a comparison" in tb["disclaimer"]
    assert tb["plotted"] is False and tb["ranked"] is False
    assert tb["rows"]
    for row in tb["rows"]:
        assert row["reproduced"] is False
        assert row["track"] == "B"
        assert "source_url" in row and "date_accessed" in row


def test_report_keeps_tracks_separate():
    report = build_report([_track_a_record()])
    assert set(report) == {"track_a", "track_b"}
    assert report["track_a"]["track"] == "A"
    assert report["track_b"]["track"] == "B"
    assert_tracks_separate(report)
    all_a_rows = [
        row
        for table in report["track_a"]["tables"].values()
        if isinstance(table, list)
        for row in table
    ]
    assert all_a_rows
    for row in all_a_rows:
        assert row.get("run_id") == "run1"
        assert row.get("seed_count") == 5
        assert "reproduced" not in row
        assert "vendor" not in row
        assert "claim" not in row
    # Bitmap: vendor keys never appear in Track A tables.
    blob = json.dumps(report["track_a"]["tables"]).lower()
    assert "claimed_metric" not in blob
    assert "source_url" not in blob
    assert "date_accessed" not in blob


def test_vendor_or_track_b_rows_are_rejected_from_track_a():
    vendor_record = {
        "run_id": "v1",
        "track": "B",
        "vendor": "Vendor X",
        "claimed_metric": "99% accuracy",
        "reproduced": False,
    }
    with pytest.raises(TrackSeparationError):
        build_report([vendor_record])
    with pytest.raises(TrackSeparationError):
        build_report([_track_a_record(), vendor_record])

    for bad_row in (
        {"run_id": "r", "vendor": "X"},
        {"run_id": "r", "reproduced": False},
        {"run_id": "r", "track": "B"},
        {"run_id": "r", "claim_text": "foo"},
        {"run_id": "r", "note": "vendor product comparison"},
    ):
        with pytest.raises(TrackSeparationError):
            assert_track_a_clean([bad_row])


def test_tracks_separate_rejects_mixed_report():
    report = build_report([_track_a_record()])
    report["track_a"]["tables"]["baseline"].append(report["track_b"]["rows"][0])
    with pytest.raises(TrackSeparationError):
        assert_tracks_separate(report)
    broken = build_report([_track_a_record()])
    broken["track_b"]["reproduced"] = True
    with pytest.raises(TrackSeparationError):
        assert_tracks_separate(broken)


def test_assert_track_a_only_rejects_vendor_row():
    vendor = track_b_table()["rows"][0]
    df = pd.DataFrame([vendor])
    with pytest.raises(TrackSeparationError):
        assert_track_a_only(df)
    with pytest.raises(TrackSeparationError):
        assert_track_a_only([_track_a_record(), vendor])
    # The clean Track A frame passes.
    assert_track_a_only(pd.DataFrame([_track_a_record()]))


def test_assert_track_b_only_requires_reproduced_false_and_disclaimer():
    tb = track_b_table()
    df = pd.DataFrame(tb["rows"])
    assert df["reproduced"].eq(False).all()
    assert df["disclaimer"].eq(TRACK_B_DISCLAIMER).all()
    assert_track_b_only(df)
    with pytest.raises(TrackSeparationError):
        assert_track_a_only(df)
    missing_disclaimer = df.drop(columns=["disclaimer"])
    with pytest.raises(TrackSeparationError):
        assert_track_b_only(missing_disclaimer)
    reproduced = df.copy()
    reproduced.loc[0, "reproduced"] = True
    with pytest.raises(TrackSeparationError):
        assert_track_b_only(reproduced)


class _FakeAxes:
    def __init__(self):
        self.calls = []

    def plot(self, x, y, **kwargs):
        self.calls.append(("plot", list(x), list(y), kwargs))

    def scatter(self, x, y, **kwargs):
        self.calls.append(("scatter", list(x), list(y), kwargs))


def test_plotting_track_a_and_track_b_on_shared_axes_raises():
    a_rows = [
        _track_a_record(),
        {**_track_a_record(), "run_id": "run2", "detection": {"miou": 0.6}},
    ]
    b_rows = track_b_table()["rows"]
    with pytest.raises(TrackSeparationError):
        plot_track_axes(_FakeAxes(), a_rows + b_rows, x="miou", y="mae")
    with pytest.raises(TrackSeparationError):
        assert_no_shared_axes(a_rows, b_rows)
    # A Track A-only plot is allowed.
    ax = _FakeAxes()
    plot_track_axes(ax, a_rows, x="miou", y="mae")
    assert len(ax.calls) == 2
    # A Track B-only plot is allowed and carries the disclaimer.
    ax_b = _FakeAxes()
    plot_track_axes(ax_b, b_rows, x="claimed_metric", y="claimed_dataset")
    assert len(ax_b.calls) == len(b_rows)


def test_vendor_context_yaml_is_versioned_and_schema_valid():
    ctx = load_vendor_context()
    assert int(ctx["version"]) >= 1
    assert ctx["rows"]
    for row in ctx["rows"]:
        for field in TRACK_SEPARATION_REQUIRED_FIELDS:
            assert field in row, f"missing {field}"
        assert row["reproduced"] is False
        assert row["disclaimer"] == TRACK_B_DISCLAIMER
        assert set(TRACK_SEPARATION_REQUIRED_FIELDS) <= set(row)


def test_dashboard_grep_guard_has_no_mixed_track_chart():
    app = Path(__file__).resolve().parents[1] / "cgl" / "dashboard" / "app.py"
    source = app.read_text(encoding="utf-8")
    chart_calls = re.findall(
        r"(?:st\.(?:line_chart|bar_chart|scatter_chart|area_chart|altair_chart|plotly_chart|vega_lite_chart)|ax\.(?:plot|scatter|bar)|plt\.(?:plot|scatter|bar))\s*\((.*?)\)",
        source,
        flags=re.S,
    )
    for call in chart_calls:
        lowered = call.lower()
        assert not ("track_a" in lowered and "track_b" in lowered), call
