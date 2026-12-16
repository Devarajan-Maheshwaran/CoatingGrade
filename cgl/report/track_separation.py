"""Runtime Track A / Track B separation guards (SRS FR-B-1..4).

Track A contains measured reimplementations on our splits.
Track B contains vendor self-reported claims, unverified, reproduced=false.
They must never share a table, axis, chart or ranking.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import yaml

TRACK_A_LABEL = (
    "Track A — reimplementation of published method; reimplemented baseline — not a vendor product"
)
TRACK_B_DISCLAIMER = (
    "Vendor figures are self-reported, unverified, from incomparable conditions. Not a comparison."
)
TRACK_B_LABEL = "Track B — self-reported, unverified, not comparable (reproduced: false)"

TRACK_SEPARATION_REQUIRED_FIELDS = (
    "vendor",
    "product",
    "claim_text",
    "claimed_metric",
    "claimed_dataset",
    "conditions",
    "source_url",
    "date_accessed",
    "reproduced",
)

VENDOR_CONTEXT_PATH = Path(__file__).with_name("vendor_context.yaml")

VENDOR_FORBIDDEN_KEYS = {
    "vendor",
    "product",
    "claim",
    "claim_text",
    "claimed_metric",
    "claimed_dataset",
    "claimed_conditions",
    "conditions",
    "date_accessed",
    "disclaimer",
    "reproduced",
    "source_url",
    "track",
}


class TrackSeparationError(AssertionError):
    """Raised when vendor numbers enter a Track A table, axis or ranking."""


def _df_attrs(obj: Any) -> dict[str, Any]:
    attrs = getattr(obj, "attrs", None)
    return dict(attrs) if isinstance(attrs, dict) else {}


def _df_columns(obj: Any) -> list[str]:
    cols = getattr(obj, "columns", None)
    if cols is None:
        return []
    return [str(c) for c in list(cols)]


def _as_rows(data: Any) -> list[dict[str, Any]]:
    if data is None:
        return []
    if isinstance(data, dict):
        if isinstance(data.get("rows"), list):
            data = data["rows"]
        else:
            return [dict(data)]
    if hasattr(data, "to_dict") and not isinstance(data, (list, tuple)):
        try:
            records = data.to_dict("records")
            if isinstance(records, list):
                return [dict(r) for r in records]
        except Exception:
            pass
    return [dict(r) for r in list(data)]


def _row_track(row: dict[str, Any]) -> str | None:
    track = row.get("track")
    if track is not None:
        return str(track).upper()
    keys = set(row)
    if keys & {
        "vendor",
        "claim_text",
        "claimed_metric",
        "claimed_dataset",
        "claimed_conditions",
        "source_url",
    }:
        return "B"
    if row.get("reproduced") is False:
        return "B"
    if "model" in row or "detection" in row or "grading" in row:
        return "A"
    return None


def assert_track_a_only(df: Any) -> None:
    """Raise if a DataFrame/table/row sequence contains Track B or vendor data."""
    attrs = _df_attrs(df)
    if str(attrs.get("track", "A")).upper() == "B":
        raise TrackSeparationError("Track B frame cannot be asserted as Track A")
    bad_cols = set(_df_columns(df)) & VENDOR_FORBIDDEN_KEYS
    bad_cols.discard("track")
    if bad_cols:
        raise TrackSeparationError(
            f"Track A frame contains forbidden Track B/vendor columns: {sorted(bad_cols)}"
        )
    for i, row in enumerate(_as_rows(df)):
        if not isinstance(row, dict):
            raise TrackSeparationError(f"Track A row {i} is not a mapping")
        track = _row_track(row)
        if track == "B" or row.get("track") == "B":
            raise TrackSeparationError(f"Track A row {i} is a Track B/vendor row")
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


def assert_track_b_only(df: Any) -> None:
    """Raise unless every row is Track B with reproduced=false and the disclaimer."""
    attrs = _df_attrs(df)
    if str(attrs.get("track", "B")).upper() == "A":
        raise TrackSeparationError("Track A frame cannot be asserted as Track B")
    rows = _as_rows(df)
    if not rows:
        return
    for i, row in enumerate(rows):
        track = _row_track(row)
        if row.get("track") != "B" and track != "B":
            raise TrackSeparationError(f"Track B row {i} must have track='B'")
        if row.get("track") != "B":
            raise TrackSeparationError(f"Track B row {i} must declare track='B'")
        if row.get("reproduced") is not False:
            raise TrackSeparationError(f"Track B row {i} must carry reproduced=false")
        disclaimer = row.get("disclaimer")
        if not isinstance(disclaimer, str) or TRACK_B_DISCLAIMER not in disclaimer:
            raise TrackSeparationError(
                f"Track B row {i} is missing the required disclaimer string"
            )


def assert_no_shared_axes(track_a: Any, track_b: Any) -> None:
    """Raise if both Track A and Track B series are handed to shared axes."""
    rows_a = _as_rows(track_a)
    rows_b = _as_rows(track_b)
    if rows_a:
        assert_track_a_only(rows_a)
    if rows_b:
        assert_track_b_only(rows_b)
    if rows_a and rows_b:
        raise TrackSeparationError(
            "Track A and Track B cannot be plotted on shared axes; use separate figures"
        )


def plot_track_axes(
    ax: Any,
    rows: Any,
    x: str,
    y: str,
    *,
    kind: str = "plot",
    **kwargs: Any,
) -> None:
    """Plot one track only; mixed Track A + Track B input raises before plotting."""
    records = _as_rows(rows)
    if not records:
        return
    tracks = {_row_track(r) for r in records}
    if "A" in tracks and "B" in tracks:
        raise TrackSeparationError(
            "Refusing to render Track A and Track B in the same chart/axes"
        )
    if "B" in tracks:
        assert_track_b_only(records)
        kwargs.setdefault("label", TRACK_B_DISCLAIMER)
        try:
            ax.set_title(f"{TRACK_B_LABEL}\n{TRACK_B_DISCLAIMER}")
        except Exception:
            pass
    elif tracks <= {"A"}:
        assert_track_a_only(records)
        try:
            ax.set_title(TRACK_A_LABEL)
        except Exception:
            pass
    else:
        raise TrackSeparationError("Plot rows must declare a valid Track A or Track B identity")
    method = getattr(ax, kind, None)
    if method is None:
        raise TrackSeparationError(f"Axes object has no method {kind!r}")
    for i, row in enumerate(records):
        xv = row.get(x, i)
        yv = row.get(y, i)
        method([xv], [yv], **kwargs)


# Backwards/forwards friendly aliases used by report or dashboard code.
assert_track_plot_clean = assert_no_shared_axes
assert_shared_axes_safe = assert_no_shared_axes


def load_vendor_context(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the static, versioned vendor context YAML (Track B)."""
    yaml_path = Path(path) if path is not None else VENDOR_CONTEXT_PATH
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TrackSeparationError("Vendor context YAML must be a mapping")
    version = raw.get("version")
    if not isinstance(version, int) or version < 1:
        raise TrackSeparationError("Vendor context YAML requires integer version >= 1")
    raw_rows = raw.get("rows")
    if not isinstance(raw_rows, list) or not raw_rows:
        raise TrackSeparationError("Vendor context YAML must contain a non-empty rows list")
    rows: list[dict[str, Any]] = []
    for i, raw_row in enumerate(raw_rows):
        if not isinstance(raw_row, dict):
            raise TrackSeparationError(f"Vendor context row {i} is not a mapping")
        missing = [f for f in TRACK_SEPARATION_REQUIRED_FIELDS if f not in raw_row]
        if missing:
            raise TrackSeparationError(
                f"Vendor context row {i} is missing required fields: {missing}"
            )
        if raw_row.get("reproduced") is not False:
            raise TrackSeparationError(
                f"Vendor context row {i} must carry reproduced=false"
            )
        row = dict(raw_row)
        row["reproduced"] = False
        row["track"] = "B"
        row["disclaimer"] = TRACK_B_DISCLAIMER
        rows.append(row)
    return {
        "version": int(version),
        "source_path": str(yaml_path),
        "disclaimer": TRACK_B_DISCLAIMER,
        "rows": rows,
    }


def load_vendor_claims(path: str | Path | None = None) -> list[dict[str, Any]]:
    return list(load_vendor_context(path)["rows"])


__all__ = [
    "TRACK_A_LABEL",
    "TRACK_B_DISCLAIMER",
    "TRACK_B_LABEL",
    "TRACK_SEPARATION_REQUIRED_FIELDS",
    "VENDOR_CONTEXT_PATH",
    "VENDOR_FORBIDDEN_KEYS",
    "TrackSeparationError",
    "assert_track_a_only",
    "assert_track_b_only",
    "assert_no_shared_axes",
    "assert_track_plot_clean",
    "assert_shared_axes_safe",
    "plot_track_axes",
    "load_vendor_context",
    "load_vendor_claims",
]
