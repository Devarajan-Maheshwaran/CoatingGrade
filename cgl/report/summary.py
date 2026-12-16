"""Plain-text report summary and on-disk report artifacts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _fmt_negative(item: dict[str, Any]) -> str:
    kind = item.get("kind") or item.get("type") or "negative_result"
    status = item.get("status", "FAILED")
    detail = (
        item.get("description")
        or item.get("detail")
        or item.get("message")
        or item.get("hypothesis")
        or item.get("reason")
        or ""
    )
    rid = item.get("run_id")
    where = f" run={rid}" if rid else ""
    scope = ""
    for key in ("model", "dataset", "shift", "seed"):
        if item.get(key) is not None:
            scope += f" {key}={item[key]}"
    return f"FAILED [{status}] {kind}{where}{scope}: {detail}"


def render_summary(report: dict[str, Any]) -> str:
    """Plain-text summary that states explicitly what FAILED / was negative."""
    ta = report.get("track_a", {})
    tb = report.get("track_b", {})
    tables = ta.get("tables", {})
    lines: list[str] = []
    lines.append("CoatingGrade Lab report summary")
    lines.append("=" * 32)
    lines.append(f"Track A tables: {', '.join(sorted(tables.keys()))}")
    for name in ("baseline", "grading", "per_shift", "conformal_risk", "provenance_ledger"):
        table = tables.get(name)
        if isinstance(table, list):
            lines.append(f"- {name}: {len(table)} rows")
    rank = tables.get("metric_rank_correlation")
    if isinstance(rank, dict) and rank.get("spearman") is not None:
        ci = rank.get("spearman_ci") or {}
        if ci:
            lines.append(
                "- metric_rank_correlation (RQ1): Spearman rho="
                f"{rank['spearman']:.3f} "
                f"[{ci.get('low', float('nan')):.3f}, {ci.get('high', float('nan')):.3f}]"
            )
        else:
            lines.append("- metric_rank_correlation (RQ1): FAILED bare rho refused (no CI)")
    else:
        lines.append("- metric_rank_correlation (RQ1): not enough models (no rho reported)")
    lines.append("")
    lines.append("What FAILED (negative results, auto-generated):")
    negatives = list(ta.get("negative_results") or [])
    if negatives:
        for item in negatives:
            lines.append(_fmt_negative(item))
    else:
        lines.append("FAILED: none triggered by this experiment matrix/run set.")
    lines.append("")
    if tb:
        lines.append(f"Track B disclaimer (reproduced={tb.get('reproduced')}): {tb.get('disclaimer')}")
    return "\n".join(lines) + "\n"


def write_report_artifacts(report: dict[str, Any], out_path: str | Path) -> dict[str, str]:
    """Write report JSON, six table JSONs, companion JSON and summary.txt."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    tables_dir = out.parent / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    tables = (report.get("track_a") or {}).get("tables") or {}
    for name, table in tables.items():
        (tables_dir / f"{name}.json").write_text(
            json.dumps(table, indent=2, sort_keys=True), encoding="utf-8"
        )
    companion = (report.get("track_a") or {}).get("companion_metadata") or {}
    companion_path = out.parent / "companion.json"
    companion_path.write_text(json.dumps(companion, indent=2, sort_keys=True), encoding="utf-8")
    # Also write a stem-specific companion next to custom report names.
    companion_stem_path = out.with_name(f"{out.stem}_companion.json")
    companion_stem_path.write_text(
        json.dumps(companion, indent=2, sort_keys=True), encoding="utf-8"
    )
    summary_path = out.parent / "summary.txt"
    summary_path.write_text(render_summary(report), encoding="utf-8")
    return {
        "report": str(out),
        "companion": str(companion_path),
        "companion_stem": str(companion_stem_path),
        "summary": str(summary_path),
        "tables_dir": str(tables_dir),
    }


__all__ = ["render_summary", "write_report_artifacts"]
