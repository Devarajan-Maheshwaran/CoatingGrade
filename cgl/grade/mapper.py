"""Standards mappers: measured area -> grade, with provenance on every call.

Mask-first rule: grade is a deterministic function of measured defect area.
There is no severity classifier anywhere in this package.

Banding convention is ``upper_inclusive``: an area exactly equal to a
threshold belongs to the lower-severity grade (e.g. 0.05 % -> Ri 1).
A ``midpoint`` convention exists only for sensitivity analysis.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Iterator

import numpy as np

from . import thresholds as T


class ProvisionalThresholdWarning(UserWarning):
    """Raised when a mapper uses provisional standards values."""


@dataclass(frozen=True)
class Provenance:
    standard: str
    edition: str
    table: str
    method: str
    values_hash: str
    banding_convention: str = "upper_inclusive"
    high_impact_unverified: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.edition == "provisional":
            warnings.warn(
                f"PROVISIONAL thresholds: {self.standard} {self.table} ({self.method}). "
                "Values must be verified against the purchased standard.",
                ProvisionalThresholdWarning,
                stacklevel=2,
            )

    @property
    def provisional(self) -> bool:
        return self.edition == "provisional"

    @property
    def warning_text(self) -> str:
        if not self.provisional:
            return ""
        extra = ""
        if self.high_impact_unverified:
            extra = " High-impact unverified values: " + ", ".join(self.high_impact_unverified) + "."
        return (
            f"PROVISIONAL — {self.standard} {self.table} ({self.method}) has not been "
            f"verified against the purchased edition.{extra}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "standard": self.standard,
            "edition": self.edition,
            "table": self.table,
            "method": self.method,
            "values_hash": self.values_hash,
            "banding_convention": self.banding_convention,
            "high_impact_unverified": list(self.high_impact_unverified),
        }


@dataclass(frozen=True)
class GradeResult:
    grade: int | float
    provenance: Provenance
    band: tuple[float | None, float | None]
    boundary_flagged: bool = False
    high_impact_unverified: bool = False

    def __int__(self) -> int:
        return int(self.grade)


@dataclass(frozen=True)
class RPercent:
    """ISO 4628-3:2024 Method 2 output: measured corroded area in percent.

    ``category`` is always ``None``.  The §5.2 category semantics (R0-R5) have
    not been verified from the purchased standard, so no lookup is invented.
    """

    percent: float
    provenance: Provenance
    category: None = None
    boundary_flagged: bool = False

    def lookup_category(self) -> None:
        raise NotImplementedError("ISO 4628-3:2024 §5.2 category semantics unverified")


class BandRange(str):
    """Band string that also compares equal to the legacy (lower, upper) tuple."""

    def __new__(cls, text: str, bounds: tuple[float | None, float | None]):
        obj = super().__new__(cls, text)
        obj._bounds = tuple(bounds)
        return obj

    @property
    def bounds(self) -> tuple[float | None, float | None]:
        return self._bounds  # type: ignore[attr-defined]

    @property
    def lower(self) -> float | None:
        return self.bounds[0]

    @property
    def upper(self) -> float | None:
        return self.bounds[1]

    def __eq__(self, other: object) -> bool:
        if isinstance(other, tuple):
            return self.bounds == other
        return str.__eq__(self, other)

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)

    def __hash__(self) -> int:
        return str.__hash__(self)


@dataclass(frozen=True)
class D610Result:
    grade: int
    band: BandRange
    distribution_type: str
    provenance: Provenance
    distribution_stats: dict[str, Any] = field(default_factory=dict)
    boundary_flagged: bool = False
    exploratory_distribution: bool = True

    @property
    def band_string(self) -> str:
        return str(self.band)

    @property
    def band_bounds(self) -> tuple[float | None, float | None]:
        return self.band.bounds

    def __iter__(self) -> Iterator[Any]:
        # Backwards-compatible unpacking: grade, band string, distribution_type
        yield self.grade
        yield self.band
        yield self.distribution_type


class PooledGradeSpaceError(ValueError):
    """Raised when code attempts to pool grades across ISO 4628 parts."""


ISO_PARTS = {
    "rusting": "ISO 4628-3",
    "blistering": "ISO 4628-2",
    "cracking": "ISO 4628-4",
    "flaking": "ISO 4628-5",
}
_PART_BY_STANDARD = {v: k for k, v in ISO_PARTS.items()}


def _normalise_part(name: str) -> str:
    if name in ISO_PARTS:
        return name
    if name in _PART_BY_STANDARD:
        return _PART_BY_STANDARD[name]
    raise PooledGradeSpaceError(f"Unknown ISO 4628 part for grade space: {name!r}")


def assert_rusting_only(spaces: Any) -> str:
    """Assert a grade space is rusting-only (ordinal Ri / R%).  Raises loudly."""
    if isinstance(spaces, str):
        spaces = [spaces]
    parts = {_normalise_part(s) for s in spaces}
    if not parts:
        raise PooledGradeSpaceError("Empty grade space")
    non_rusting = parts - {"rusting"}
    if non_rusting:
        raise PooledGradeSpaceError(
            "Pooled grade space is invalid: ISO 4628 parts do not share an area anchor. "
            f"Got {sorted(parts)}. Blistering/cracking/flaking are separate multi-output tasks."
        )
    return "rusting"


def assert_no_pooled_grade_space(spaces: Any) -> str:
    """Alias guard: reject any attempt to pool ISO 4628 parts across a 0-5 space."""
    return assert_rusting_only(spaces)


def pool_grade_spaces(*spaces: str) -> str:
    """Attempt to pool ISO parts into one ordinal grade space.  Always guarded."""
    flat: list[str] = []
    for s in spaces:
        if isinstance(s, (list, tuple, set)):
            flat.extend(s)
        else:
            flat.append(s)
    parts = {_normalise_part(s) for s in flat}
    if len(parts) > 1:
        raise PooledGradeSpaceError(
            "Cannot pool grades across ISO 4628 parts: "
            + ", ".join(f"{p} ({ISO_PARTS[p]})" for p in sorted(parts))
        )
    if parts != {"rusting"}:
        raise PooledGradeSpaceError(
            f"Only the rusting grade space is ordinal and pooled-safe; got {sorted(parts)}."
        )
    return "rusting"


def _validate_area(area_pct: float) -> float:
    try:
        value = float(area_pct)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"area_pct must be a number, got {area_pct!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"area_pct must be finite, got {value!r}")
    if value < 0.0 or value > 100.0:
        raise ValueError(f"area_pct must be in [0, 100], got {value!r}")
    return value


def area_pct(mask: np.ndarray, roi_mask: np.ndarray) -> float:
    """Measured defect area as percent of an explicit ROI.  ROI is never inferred."""
    if roi_mask is None:
        raise ValueError("roi_mask is required; ROI must be explicit")
    m = np.asarray(mask)
    r = np.asarray(roi_mask)
    if m.shape != r.shape:
        raise ValueError(f"mask shape {m.shape} != roi_mask shape {r.shape}")
    m_bool = m.astype(bool)
    r_bool = r.astype(bool)
    roi_pixels = int(r_bool.sum())
    if roi_pixels == 0:
        raise ValueError("roi_mask is empty; cannot compute area percent")
    defect_pixels = int(np.logical_and(m_bool, r_bool).sum())
    return 100.0 * defect_pixels / roi_pixels


def is_boundary_adjacent(
    area_pct_value: float,
    thresholds: tuple[float, ...] = T.ISO_RI_THRESHOLD_PCTS,
    relative_tolerance: float = 0.20,
) -> bool:
    """True if area % lies within +/- relative_tolerance (default 20 %) of any threshold."""
    value = float(area_pct_value)
    for t in thresholds:
        if t > 0 and abs(value - t) <= relative_tolerance * t:
            return True
    return False


def _provenance_iso_ri(convention: str) -> Provenance:
    return Provenance(
        standard=T.ISO_RI_STANDARD,
        edition=T.ISO_RI_EDITION,
        table=T.ISO_RI_TABLE,
        method="Method 1 (Ri, pictorial area bands)",
        values_hash=T.values_hash_iso_ri(),
        banding_convention=convention,
        high_impact_unverified=("iso_ri_5_upper_pct=35.0",),
    )


def _ri_band(grade: int) -> tuple[float | None, float | None]:
    if grade == 0:
        return (0.0, 0.0)
    lower = T.ISO_RI_UPPER_BOUNDS[grade - 1]
    if grade == 5:
        return (lower, None)
    return (lower, T.ISO_RI_UPPER_BOUNDS[grade])


def iso_ri(
    area_pct_value: float,
    *,
    convention: str = "upper_inclusive",
    relative_tolerance: float = 0.20,
) -> GradeResult:
    """Map measured corroded area % to ISO 4628-3 Ri grade (0-5).

    Provisional values; see ``cgl.grade.thresholds``.  Default convention is
    upper-inclusive.  ``convention='midpoint'`` returns a half-step grade only
    when the area sits exactly on a threshold, for sensitivity analysis only.
    """
    value = _validate_area(area_pct_value)
    if convention not in ("upper_inclusive", "midpoint"):
        raise ValueError(f"Unknown banding convention: {convention!r}")
    prov = _provenance_iso_ri(convention)

    grade: int | float
    if value <= 0.0:
        grade = 0
    else:
        grade = 5
        for g in range(1, 6):
            bound = T.ISO_RI_UPPER_BOUNDS[g]
            if value <= bound:
                grade = g
                break
        if convention == "midpoint" and isinstance(grade, int) and 1 <= grade <= 5:
            if value == T.ISO_RI_UPPER_BOUNDS[grade] and grade < 5:
                grade = grade + 0.5

    # band for midpoint exact-boundary values: between the two integer bands
    if isinstance(grade, float):
        lo_grade = int(math.floor(grade))
        hi_grade = int(math.ceil(grade))
        band = (_ri_band(lo_grade)[0], _ri_band(hi_grade)[1])
    else:
        band = _ri_band(int(grade))

    flagged = is_boundary_adjacent(value, T.ISO_RI_THRESHOLD_PCTS, relative_tolerance)
    high_impact = abs(value - T.HIGH_IMPACT_UNVERIFIED["iso_ri_5_upper_pct"]) <= (
        relative_tolerance * T.HIGH_IMPACT_UNVERIFIED["iso_ri_5_upper_pct"]
    )
    result = GradeResult(
        grade=grade,
        provenance=prov,
        band=band,
        boundary_flagged=flagged,
        high_impact_unverified=high_impact,
    )
    warnings.warn(f"GradeResult carries provisional provenance: {prov.warning_text}", ProvisionalThresholdWarning, stacklevel=2)
    return result


def iso_r_pct(area_pct_value: float, *, relative_tolerance: float = 0.20) -> RPercent:
    """ISO 4628-3:2024 Method 2: return measured corroded area percent.

    Does not invent an R0-R5 category.  ``lookup_category()`` raises.
    """
    value = _validate_area(area_pct_value)
    prov = Provenance(
        standard=T.ISO_RI_STANDARD,
        edition=T.ISO_RI_EDITION,
        table=T.ISO_R_PCT_TABLE,
        method="Method 2 (R% estimated corroded area)",
        values_hash=T.values_hash_iso_r_pct(),
        banding_convention="not_applicable",
        high_impact_unverified=("iso_ri_5_upper_pct=35.0",),
    )
    return RPercent(
        percent=value,
        provenance=prov,
        category=None,
        boundary_flagged=is_boundary_adjacent(value, T.ISO_R_PCT_THRESHOLD_PCTS, relative_tolerance),
    )


# --------------------------------------------------------------------------
# ASTM D610
# --------------------------------------------------------------------------


def _label_components(mask: np.ndarray) -> list[dict[str, Any]]:
    """4-connected component labelling without external dependencies."""
    m = np.asarray(mask).astype(bool)
    if m.ndim != 2:
        raise ValueError("mask must be 2-D")
    h, w = m.shape
    visited = np.zeros_like(m, dtype=bool)
    comps: list[dict[str, Any]] = []
    for y0 in range(h):
        for x0 in range(w):
            if not m[y0, x0] or visited[y0, x0]:
                continue
            stack = [(y0, x0)]
            visited[y0, x0] = True
            pixels: list[tuple[int, int]] = []
            while stack:
                y, x = stack.pop()
                pixels.append((y, x))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and m[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
            ys = np.array([p[0] for p in pixels], dtype=float)
            xs = np.array([p[1] for p in pixels], dtype=float)
            comps.append(
                {
                    "area": len(pixels),
                    "centroid": (float(ys.mean()), float(xs.mean())),
                }
            )
    return comps


def distribution_stats(mask: np.ndarray | None) -> dict[str, Any]:
    """Raw mask statistics for the exploratory ASTM distribution type."""
    if mask is None:
        return {"available": False}
    m = np.asarray(mask).astype(bool)
    comps = _label_components(m)
    n = len(comps)
    total = int(m.sum())
    if n == 0:
        return {
            "available": True,
            "component_count": 0,
            "component_areas": [],
            "size_histogram": {},
            "area_cv": 0.0,
            "max_component_fraction": 0.0,
            "centroid_spread_ratio": 0.0,
            "spatial_clustering": 0.0,
            "nearest_neighbour_cv": 0.0,
        }
    areas = np.array([c["area"] for c in comps], dtype=float)
    centroids = np.array([c["centroid"] for c in comps], dtype=float)
    h, w = m.shape
    diag = math.hypot(h, w) or 1.0
    if n >= 2:
        dists = []
        for i in range(n):
            d = np.sqrt(((centroids - centroids[i]) ** 2).sum(axis=1))
            d[i] = np.inf
            dists.append(float(d.min()))
        d_arr = np.array(dists)
        nn_cv = float(d_arr.std() / d_arr.mean()) if d_arr.mean() > 0 else 0.0
        spread = float(
            math.sqrt((centroids[:, 0].std() ** 2) + (centroids[:, 1].std() ** 2)) / diag
        )
    else:
        nn_cv = 0.0
        spread = 0.0
    size_bins = (
        ("1-4", 1, 4),
        ("5-16", 5, 16),
        ("17-64", 17, 64),
        ("65-256", 65, 256),
        ("257+", 257, None),
    )
    histogram: dict[str, int] = {}
    for label, lo, hi in size_bins:
        if hi is None:
            count = int(np.sum(areas >= lo))
        else:
            count = int(np.sum((areas >= lo) & (areas <= hi)))
        histogram[label] = count
    return {
        "available": True,
        "component_count": n,
        "component_areas": areas.tolist(),
        "size_histogram": histogram,
        "area_cv": float(areas.std() / areas.mean()) if areas.mean() > 0 else 0.0,
        "max_component_fraction": float(areas.max() / total) if total else 0.0,
        "centroid_spread_ratio": spread,
        "spatial_clustering": spread,
        "nearest_neighbour_cv": nn_cv,
    }


def classify_distribution(stats: dict[str, Any]) -> str:
    """Thin replaceable heuristic: S / G / P / H / UNKNOWN.

    Exploratory only.  Not ordinal and excluded from the CRC loss.
    Returns UNKNOWN when statistics are ambiguous.
    """
    if not stats.get("available") or stats.get("component_count", 0) == 0:
        return "UNKNOWN"
    n = stats["component_count"]
    max_frac = stats["max_component_fraction"]
    spread = stats["centroid_spread_ratio"]
    areas = stats["component_areas"]
    median_area = float(np.median(areas)) if areas else 0.0

    votes: set[str] = set()
    if n >= 10 and median_area <= 9.0 and max_frac < 0.25:
        votes.add("P")
    if n <= 5 and max_frac >= 0.5 and spread < 0.35:
        votes.add("S")
    if stats["area_cv"] < 1.5 and spread > 0.5:
        votes.add("G")
    if len(votes) == 1:
        return votes.pop()
    if len(votes) > 1:
        # mixed evidence -> hybrid only when both spot/general features clear
        if "S" in votes and "G" in votes:
            return "H"
        return "UNKNOWN"
    return "UNKNOWN"


def _d610_band_bounds(grade: int) -> tuple[float | None, float | None]:
    if grade == 10:
        return (0.0, T.ASTM_D610_UPPER_BOUNDS[10])
    if grade == 0:
        return (T.ASTM_D610_UPPER_BOUNDS[1], None)
    lower = T.ASTM_D610_UPPER_BOUNDS[grade + 1]
    upper = T.ASTM_D610_UPPER_BOUNDS[grade]
    return (lower, upper)


_D610_BAND_STRINGS = {
    10: "<=0.01",
    9: ">0.01-0.03",
    8: ">0.03-0.1",
    7: ">0.1-0.3",
    6: ">0.3-1.0",
    5: ">1.0-3.0",
    4: ">3-10",
    3: ">10-16",
    2: ">16-33",
    1: ">33-50",
    0: ">50",
}


def _d610_band(grade: int) -> BandRange:
    bounds = _d610_band_bounds(grade)
    return BandRange(_D610_BAND_STRINGS[grade], bounds)


def astm_d610(
    area_pct_value: float,
    mask: np.ndarray | None = None,
    *,
    relative_tolerance: float = 0.20,
) -> D610Result:
    """Map area % to (rust grade 10..0, band, distribution type).

    Distribution type S/G/P/H/UNKNOWN is computed from connected components
    when ``mask`` is given, else UNKNOWN.  It is exploratory and excluded from
    the CRC loss.
    """
    value = _validate_area(area_pct_value)
    prov = Provenance(
        standard=T.ASTM_D610_STANDARD,
        edition=T.ASTM_D610_EDITION,
        table=T.ASTM_D610_TABLE,
        method="§5.3/§5.5 area-percent rust grade",
        values_hash=T.values_hash_astm_d610(),
        banding_convention="upper_inclusive",
    )
    if value <= T.ASTM_D610_UPPER_BOUNDS[10]:
        grade = 10
    elif value > T.ASTM_D610_UPPER_BOUNDS[1]:
        grade = 0
    else:
        grade = 0
        for g in range(9, 0, -1):
            if value <= T.ASTM_D610_UPPER_BOUNDS[g]:
                grade = g
                break
    stats = distribution_stats(mask)
    dist_type = classify_distribution(stats)
    return D610Result(
        grade=grade,
        band=_d610_band(grade),
        distribution_type=dist_type,
        provenance=prov,
        distribution_stats=stats,
        boundary_flagged=is_boundary_adjacent(value, T.ASTM_D610_THRESHOLD_PCTS, relative_tolerance),
        exploratory_distribution=True,
    )
