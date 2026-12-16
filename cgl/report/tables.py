"""Report tables with hard Track A / Track B separation.

Track A = head-to-head reimplemented baselines on our splits (measured).
Track B = vendor self-reported claims, unverified, reproduced=false.
They never share a table, axis, column or ranking.
"""
from __future__ import annotations

from typing import Any, Iterable

from cgl.data.registry import QualitativeOnlyError, assert_metric_table_dataset
from cgl.metrics.rank import rq1_analysis

from .provenance_ledger import build_provenance_ledger
from .track_separation import (
    TRACK_A_LABEL,
    TRACK_B_DISCLAIMER,
    TRACK_B_LABEL,
    VENDOR_FORBIDDEN_KEYS,
    TrackSeparationError,
    assert_track_a_only,
    assert_track_b_only,
    load_vendor_claims,
    load_vendor_context,
)

# Static context table loaded from the versioned vendor_context.yaml.
VENDOR_CLAIMS: list[dict[str, Any]] = load_vendor_claims()
VENDOR_CONTEXT = load_vendor_context()


def track_b_table() -> dict[str, Any]:
    rows = []
    for r in load_vendor_claims():
        row = dict(r)
        row["reproduced"] = False
        row["track"] = "B"
        row["disclaimer"] = TRACK_B_DISCLAIMER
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
        "vendor_context_version": VENDOR_CONTEXT["version"],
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


def _mean(vals: Iterable[float | None]) -> float | None:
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
                "fnr_at_fpr_0.01": det.get("fnr_at_fpr_0.01"),
                "fnr_at_fpr_0.05": det.get("fnr_at_fpr_0.05"),
                "effective_n_groups": r.get("n_test_groups"),
            }
        )
    return rows


def grading_table(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records = _run_rows(records)
    rows = []
    for r in records:
        g = r.get("grading") or {}
        b = r.get("grading_boundary_split") or {}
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
                "mae_including_boundary": (b.get("including_boundary") or b.get("all") or {}).get("mae"),
                "mae_excluding_boundary": (b.get("excluding_boundary") or {}).get("mae"),
                "mae_boundary_only": (b.get("boundary_only") or {}).get("mae"),
                "boundary_fraction": b.get("boundary_fraction"),
                "effective_n_groups": r.get("n_test_groups"),
            }
        )
    return rows


def rank_table(
    records: list[dict[str, Any]],
    *,
    B: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """RQ1 metric-rank table; includes bootstrap CI and leave-one-model-out rows."""
    records = _run_rows(records)
    by_model: dict[str, dict[str, list[float]]] = {}
    run_ids: dict[str, list[str]] = {}
    seed_counts: dict[str, list[int]] = {}
    for r in records:
        if not r.get("detection") or not r.get("grading"):
            continue
        m = str(r.get("model"))
        by_model.setdefault(m, {"miou": [], "mae": []})
        by_model[m]["miou"].append(float(r["detection"].get("miou", 0.0)))
        by_model[m]["mae"].append(float(r["grading"].get("mae", 0.0)))
        if r.get("run_id") is not None:
            run_ids.setdefault(m, []).append(str(r["run_id"]))
        seed_counts.setdefault(m, []).append(int(r.get("seed_count", 1) or 1))
    models = sorted(by_model)
    x = [_mean(by_model[m]["miou"]) for m in models]
    y = [_mean(by_model[m]["mae"]) for m in models]
    result: dict[str, Any] = {
        "research_question": "RQ1",
        "models": models,
        "detection_miou": x,
        "grading_mae": y,
        "rows": [
            {
                "model": m,
                "run_id": run_ids.get(m, [None])[0] if run_ids.get(m) else None,
                "seed_count": max(seed_counts.get(m, [1]) or [1]),
                "detection_miou": a,
                "grading_mae": b,
            }
            for m, a, b in zip(models, x, y)
        ],
    }
    valid = [(m, a, b) for m, a, b in zip(models, x, y) if a is not None and b is not None]
    if len(valid) >= 2:
        vm, vx, vy = zip(*valid)
        rq1 = rq1_analysis(
            list(vm),
            list(vx),
            list(vy),
            detection_name="miou",
            grading_name="mae",
            B=B,
            seed=seed,
            alpha=alpha,
        )
        result.update(
            {
                "n_models": rq1["n_models"],
                "spearman": rq1["spearman"],
                "kendall": rq1["kendall"],
                "spearman_ci": rq1["spearman_ci"],
                "kendall_ci": rq1["kendall_ci"],
                "bootstrap_ci": rq1["bootstrap_ci"],
                "B": rq1["B"],
                "seed": rq1["seed"],
                "alpha": rq1["alpha"],
                "leave_one_model_out": rq1["leave_one_model_out"],
            }
        )
    else:
        result["leave_one_model_out"] = []
    return result


metric_rank_table = rank_table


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


def provenance_ledger_table(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Provenance ledger as a table; every row carries run_id + seed_count."""
    records = _run_rows(records)
    rows: list[dict[str, Any]] = []
    for r in records:
        prov = r.get("provenance")
        if isinstance(prov, dict) and prov:
            if isinstance(prov.get("entries"), list):
                entries = prov["entries"]
            else:
                entries = [prov]
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                rows.append(
                    {
                        "run_id": r.get("run_id"),
                        "seed_count": r.get("seed_count", 1),
                        "source": f"run:{r.get('run_id')}",
                        "standard": entry.get("standard"),
                        "edition": entry.get("edition"),
                        "table": entry.get("table"),
                        "method": entry.get("method"),
                        "values_hash": entry.get("values_hash"),
                        "warning": entry.get("warning", ""),
                        "high_impact_unverified": entry.get("high_impact_unverified", []),
                    }
                )
    if not rows:
        ledger = build_provenance_ledger(records)
        first = records[0] if records else {}
        for entry in ledger.to_dict().get("entries", []):
            rows.append(
                {
                    "run_id": first.get("run_id"),
                    "seed_count": first.get("seed_count", 1),
                    **entry,
                }
            )
    return rows


def companion_metadata(tables: dict[str, Any]) -> dict[str, Any]:
    """Every table cell carries run_id + seed_count in a companion JSON."""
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
        elif isinstance(table, dict):
            entries = []
            if isinstance(table.get("rows"), list):
                for i, row in enumerate(table["rows"]):
                    if isinstance(row, dict):
                        entries.append(
                            {
                                "row": i,
                                "run_id": row.get("run_id"),
                                "seed_count": row.get("seed_count"),
                            }
                        )
            if entries:
                cells[name] = entries
            else:
                cells[name] = [{"row": 0, "run_id": "all", "seed_count": 1}]
    return {"cells": cells}


def _matrix_cells(matrix_spec: Any) -> list[dict[str, Any]] | None:
    if matrix_spec is None:
        return None
    if hasattr(matrix_spec, "expand"):
        return list(matrix_spec.expand())
    if isinstance(matrix_spec, dict):
        models = matrix_spec.get("models") or []
        datasets = matrix_spec.get("datasets") or []
        shifts = matrix_spec.get("shifts") or ["none"]
        seeds = matrix_spec.get("seeds") or [0]
        return [
            {"model": m, "dataset": d, "shift": s, "seed": int(seed)}
            for m in models
            for d in datasets
            for s in shifts
            for seed in seeds
        ]
    return None


def negative_results(
    records: list[dict[str, Any]],
    matrix_spec: Any = None,
) -> list[dict[str, Any]]:
    """Auto-generate negative results from failures and the experiment matrix."""
    out: list[dict[str, Any]] = []
    for r in records:
        rid = r.get("run_id")
        for item in r.get("hypothesis_results", []) or []:
            if isinstance(item, dict) and item.get("supported") is False:
                out.append(
                    {
                        "kind": item.get("kind", "hypothesis_unsupported"),
                        "status": "FAILED",
                        **{k: v for k, v in item.items() if k not in {"run_id", "kind", "status"}},
                        "run_id": rid,
                    }
                )
        for item in r.get("negative_results", []) or []:
            if isinstance(item, dict):
                out.append(
                    {
                        "kind": item.get("kind", "negative_result"),
                        "status": "FAILED",
                        **{k: v for k, v in item.items() if k not in {"run_id", "kind", "status"}},
                        "run_id": rid,
                    }
                )
        status = r.get("status")
        if status not in (None, "completed"):
            out.append(
                {
                    "run_id": rid,
                    "kind": "run_not_completed",
                    "status": "FAILED",
                    "model": r.get("model"),
                    "dataset": r.get("dataset"),
                    "shift": r.get("shift"),
                    "description": f"run status={status!r} (expected 'completed')",
                }
            )
        c = r.get("conformal") or {}
        risk = c.get("empirical_risk")
        alpha = c.get("alpha")
        if risk is not None and alpha is not None and float(risk) > float(alpha) + 1e-12:
            out.append(
                {
                    "run_id": rid,
                    "kind": "conformal_risk_exceeded_alpha",
                    "status": "FAILED",
                    "model": r.get("model"),
                    "dataset": r.get("dataset"),
                    "shift": r.get("shift"),
                    "description": (
                        f"empirical risk {risk} > alpha {alpha}; conformal guarantee broken "
                        "(expected under distribution shift)"
                    ),
                }
            )
        if r.get("hypothesis_supported") is False:
            out.append(
                {
                    "run_id": rid,
                    "kind": "hypothesis_unsupported",
                    "status": "FAILED",
                    "model": r.get("model"),
                    "dataset": r.get("dataset"),
                    "shift": r.get("shift"),
                    "description": str(r.get("hypothesis") or "hypothesis not supported"),
                }
            )
    expected = _matrix_cells(matrix_spec)
    if expected is not None:
        present = {
            (
                str(r.get("model")),
                str(r.get("dataset")),
                str(r.get("shift", "none")),
                int(r.get("seed", 0)),
            )
            for r in records
        }
        for cell in expected:
            key = (
                str(cell.get("model")),
                str(cell.get("dataset")),
                str(cell.get("shift", "none")),
                int(cell.get("seed", 0)),
            )
            if key not in present:
                out.append(
                    {
                        "run_id": None,
                        "kind": "matrix_cell_missing",
                        "status": "FAILED",
                        "model": cell.get("model"),
                        "dataset": cell.get("dataset"),
                        "shift": cell.get("shift"),
                        "seed": cell.get("seed"),
                        "description": (
                            "experiment matrix cell has no completed run/record; "
                            "missing seeds are reported, not hidden"
                        ),
                    }
                )
    return out


negative_results_from_matrix = negative_results


def build_report(
    records: list[dict[str, Any]],
    *,
    matrix_spec: Any = None,
    matrix: Any = None,
    B: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    records = _run_rows(list(records))
    spec = matrix_spec if matrix_spec is not None else matrix
    track_a_tables = {
        "baseline": baseline_table(records),
        "grading": grading_table(records),
        "metric_rank_correlation": rank_table(records, B=B, seed=seed, alpha=alpha),
        "per_shift": per_shift_table(records),
        "conformal_risk": conformal_risk_table(records),
        "provenance_ledger": provenance_ledger_table(records),
    }
    ledger = build_provenance_ledger(records)
    report = {
        "track_a": {
            "track": "A",
            "label": TRACK_A_LABEL,
            "tables": track_a_tables,
            "companion_metadata": companion_metadata(track_a_tables),
            "negative_results": negative_results(records, spec),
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
    assert_track_b_only(tb.get("rows", []))
    rows_a = [r for t in ta.get("tables", {}).values() if isinstance(t, list) for r in t]
    assert_track_a_only(rows_a)
    if any(str(r.get("claim_text", "")).lower() for r in rows_a):
        raise TrackSeparationError("Track A rows must not contain Track B claim fields")
    vendor_ids = {id(r) for r in tb.get("rows", [])}
    for row in rows_a:
        if id(row) in vendor_ids:
            raise TrackSeparationError("A Track B row object leaked into Track A")
