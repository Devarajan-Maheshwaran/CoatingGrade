"""Report tables with hard Track A / Track B separation.

Track A = head-to-head reimplemented baselines on our splits (measured).
Track B = vendor self-reported claims, unverified, reproduced=false.
They never share a table, axis, column or ranking.
"""
from __future__ import annotations

from typing import Any, Iterable

from cgl.data.registry import QualitativeOnlyError, assert_metric_table_dataset
from cgl.metrics.rank import kendall_tau, leave_one_model_out_sensitivity, spearman

from .provenance_ledger import build_provenance_ledger

TRACK_A_LABEL = "Track A — reimplementation of published method; reimplemented baseline — not a vendor product"
TRACK_B_DISCLAIMER = (
    "Vendor figures are self-reported, unverified, from incomparable conditions. Not a comparison."
)
TRACK_B_LABEL = "Track B — self-reported, unverified, not comparable (reproduced: false)"

VENDOR_FORBIDDEN_KEYS = {
    "vendor",
    "product",
    "claim",
    "claim_text",
    "claimed_metric",
    "claimed_conditions",
    "date_accessed",
    "reproduced",
    "track",
}

# Static context table only.  Never plotted, never ranked, never mixed with Track A.
VENDOR_CLAIMS: list[dict[str, Any]] = [
    {
        "vendor": "Vendor A (placeholder — replace with sourced claim)",
        "product": "Coating inspection CV product",
        "claim_text": "Self-reported corrosion detection accuracy",
        "claimed_metric": "self-reported accuracy (not reproducible)",
        "claimed_conditions": "undisclosed",
        "source_url": "https://example.invalid/vendor-a",
        "date_accessed": "2026-12-16",
        "reproduced": False,
    },
    {
        "vendor": "Vendor B (placeholder — replace with sourced claim)",
        "product": "Coating condition grading product",
        "claim_text": "Self-reported grade agreement",
        "claimed_metric": "self-reported agreement (not reproducible)",
        "claimed_conditions": "undisclosed",
        "source_url": "https://example.invalid/vendor-b",
        "date_accessed": "2026-12-16",
        "reproduced": False,
    },
]


class TrackSeparationError(AssertionError):
    """Raised when vendor numbers enter a Track A table, axis or ranking."""


def track_b_table() -> dict[str, Any]:
    rows = []
    for r in VENDOR_CLAIMS:
        row = dict(r)
        row["reproduced"] = False
        row["track"] = "B"
        rows.append(row)
    return {
        "track": "B",
        "label": TRACK_B_LABEL,
        "disclaimer": TRACK_B_DISCLAIMER,
        "reproduced": False,
        "rows": rows,
        "plotted": False,
        "ranked": False,
        "share_axis_with_track_a": False,
    }


def assert_track_a_clean(rows: Iterable[dict[str, Any]]) -> None:
    """Reject any Track B / vendor field in Track A rows."""
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise TrackSeparationError(f"Track A row {i} is not a mapping")
        assert_metric_table_dataset(row.get("dataset"))
        if row.get("qualitative_only") is True:
            raise QualitativeOnlyError(
                f"Track A row {i} is marked qualitative_only=True and cannot enter a metric table."
            )
        if row.get("track") not in (None, "A"):
            raise TrackSeparationError(f"Track A row {i} has track={row.get('track')!r}")
        if row.get("reproduced") is False:
            raise TrackSeparationError(f"Track A row {i} has reproduced=false (vendor claim)")
        bad = set(row.keys()) & VENDOR_FORBIDDEN_KEYS
        bad.discard("track")
        if bad:
            raise TrackSeparationError(
                f"Track A row {i} contains forbidden Track B/vendor keys: {sorted(bad)}"
            )
        for key, value in row.items():
            if isinstance(value, str) and "vendor" in value.lower():
                raise TrackSeparationError(f"Track A row {i} field {key!r} mentions vendor")


def _mean(vals: Iterable[float]) -> float | None:
    vals = [float(v) for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def _run_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    assert_track_a_clean(records)
    return records


def baseline_table(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records = _run_rows(records)
    rows = []
    for r in records:
        det = r.get("detection") or {}
        rows.append(
            {
                "run_id": r.get("run_id"),
                "seed_count": r.get("seed_count", 1),
                "model": r.get("model"),
                "dataset": r.get("dataset"),
                "seed": r.get("seed"),
                "miou": det.get("miou"),
                "dice": det.get("dice"),
                "pixel_precision": det.get("pixel_precision"),
                "pixel_recall": det.get("pixel_recall"),
                "effective_n_groups": r.get("n_test_groups"),
            }
        )
    return rows


def grading_table(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records = _run_rows(records)
    rows = []
    for r in records:
        g = r.get("grading") or {}
        rows.append(
            {
                "run_id": r.get("run_id"),
                "seed_count": r.get("seed_count", 1),
                "model": r.get("model"),
                "dataset": r.get("dataset"),
                "mae": g.get("mae"),
                "qwk": g.get("qwk"),
                "within_1": g.get("within_1"),
                "under_grading_rate": g.get("under_grading_rate"),
                "severe_miss_rate": g.get("severe_miss_rate"),
                "effective_n_groups": r.get("n_test_groups"),
            }
        )
    return rows


def rank_table(records: list[dict[str, Any]]) -> dict[str, Any]:
    records = _run_rows(records)
    by_model: dict[str, dict[str, list[float]]] = {}
    for r in records:
        if not r.get("detection") or not r.get("grading"):
            continue
        m = str(r.get("model"))
        by_model.setdefault(m, {"miou": [], "mae": []})
        by_model[m]["miou"].append(float(r["detection"].get("miou", 0.0)))
        by_model[m]["mae"].append(float(r["grading"].get("mae", 0.0)))
    models = sorted(by_model)
    x = [_mean(by_model[m]["miou"]) for m in models]
    y = [_mean(by_model[m]["mae"]) for m in models]
    result: dict[str, Any] = {"models": models, "detection_miou": x, "grading_mae": y}
    valid = [(m, a, b) for m, a, b in zip(models, x, y) if a is not None and b is not None]
    if len(valid) >= 2:
        vm, vx, vy = zip(*valid)
        result["spearman"] = spearman(list(vx), list(vy))
        result["kendall"] = kendall_tau(list(vx), list(vy))
    if len(valid) >= 3:
        result["leave_one_model_out"] = leave_one_model_out_sensitivity(
            list(vm), list(vx), list(vy)
        )
    else:
        result["leave_one_model_out"] = []
    return result


def conformal_risk_table(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records = _run_rows(records)
    rows = []
    for r in records:
        c = r.get("conformal") or {}
        rows.append(
            {
                "run_id": r.get("run_id"),
                "seed_count": r.get("seed_count", 1),
                "model": r.get("model"),
                "dataset": r.get("dataset"),
                "alpha": c.get("alpha"),
                "beta": c.get("beta"),
                "lambda_hat": c.get("lambda_hat"),
                "empirical_risk": c.get("empirical_risk"),
                "coverage": c.get("coverage"),
                "loss": c.get("loss"),
                "loss_marker": c.get("loss_marker"),
                "per_grade_risk": c.get("per_grade_risk") or {},
                "per_condition_risk": c.get("per_condition_risk") or {},
                "marginal_risk": c.get("marginal_risk"),
                "per_grade_risk_vs_alpha": c.get("per_grade_risk_vs_alpha") or {},
                "per_condition_risk_vs_alpha": c.get("per_condition_risk_vs_alpha") or {},
            }
        )
    return rows


def per_shift_table(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records = _run_rows(records)
    rows = []
    for r in records:
        det = r.get("detection") or {}
        g = r.get("grading") or {}
        c = r.get("conformal") or {}
        rows.append(
            {
                "run_id": r.get("run_id"),
                "seed_count": r.get("seed_count", 1),
                "shift": r.get("shift", "none"),
                "model": r.get("model"),
                "dataset": r.get("dataset"),
                "miou": det.get("miou"),
                "mae": g.get("mae"),
                "under_grading_rate": g.get("under_grading_rate"),
                "conformal_empirical_risk": c.get("empirical_risk"),
            }
        )
    return rows


def companion_metadata(tables: dict[str, Any]) -> dict[str, Any]:
    """Every table row carries run_id + seed_count in a companion JSON."""
    cells: dict[str, list[dict[str, Any]]] = {}
    for name, table in tables.items():
        if isinstance(table, list):
            cells[name] = [
                {
                    "row": i,
                    "run_id": row.get("run_id"),
                    "seed_count": row.get("seed_count"),
                }
                for i, row in enumerate(table)
            ]
    return {"cells": cells}


def negative_results(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in records:
        for item in r.get("hypothesis_results", []) or []:
            if isinstance(item, dict) and item.get("supported") is False:
                out.append({"run_id": r.get("run_id"), **item})
    return out


def build_report(records: list[dict[str, Any]]) -> dict[str, Any]:
    records = _run_rows(list(records))
    track_a_tables = {
        "baseline": baseline_table(records),
        "grading": grading_table(records),
        "metric_rank_correlation": rank_table(records),
        "per_shift": per_shift_table(records),
        "conformal_risk": conformal_risk_table(records),
    }
    ledger = build_provenance_ledger(records)
    report = {
        "track_a": {
            "track": "A",
            "label": TRACK_A_LABEL,
            "tables": track_a_tables,
            "companion_metadata": companion_metadata(track_a_tables),
            "negative_results": negative_results(records),
            "provenance_ledger": ledger.to_dict(),
        },
        "track_b": track_b_table(),
    }
    assert_tracks_separate(report)
    return report


def assert_tracks_separate(report: dict[str, Any]) -> None:
    """Structural check: Track B rows never appear in Track A tables/axes."""
    if "track_a" not in report or "track_b" not in report:
        raise TrackSeparationError("Report must have separate track_a and track_b sections")
    ta = report["track_a"]
    tb = report["track_b"]
    if ta.get("track") != "A" or tb.get("track") != "B":
        raise TrackSeparationError("Track labels must be A and B")
    if tb.get("reproduced") is not False:
        raise TrackSeparationError("Track B must always have reproduced=false")
    if not tb.get("disclaimer"):
        raise TrackSeparationError("Track B requires a disclaimer")
    for row in tb.get("rows", []):
        if row.get("reproduced") is not False:
            raise TrackSeparationError("Every Track B row must be reproduced=false")
    rows_a = [r for t in ta.get("tables", {}).values() if isinstance(t, list) for r in t]
    assert_track_a_clean(rows_a)
    vendor_ids = {id(r) for r in tb.get("rows", [])}
    for row in rows_a:
        if id(row) in vendor_ids:
            raise TrackSeparationError("A Track B row object leaked into Track A")
