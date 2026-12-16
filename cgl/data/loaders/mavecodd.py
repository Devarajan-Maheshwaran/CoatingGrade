"""MaVeCoDD loader: qualitative-only, no grades, fuzzy ROI positives.

Any attempt to use these samples in a metric table must fail (see
``cgl.data.registry.assert_metric_eligible``).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from cgl.data.errors import DatasetNotAvailable  # noqa: F401  (re-export for callers)
from cgl.data.loaders._common import (
    ensure_dataset_available,
    iter_image_paths,
    load_metadata_index,
    lookup_metadata,
)
from cgl.data.registry import QualitativeOnlyError, get_dataset
from cgl.data.sample import Sample


def _pick(value: Any, *keys: str) -> Any:
    if not isinstance(value, dict):
        return None
    for key in keys:
        if value.get(key) not in (None, ""):
            return value[key]
    return None


def _group_id(rel: Path, row: dict[str, Any]) -> str:
    explicit = _pick(row, "group_id")
    if explicit:
        return str(explicit)
    site = _pick(row, "site", "site_id")
    vessel = _pick(row, "vessel", "vessel_id")
    if site and vessel:
        return f"{site}/{vessel}"
    if vessel:
        return str(vessel)
    if site:
        return str(site)
    dirs = [
        part
        for part in rel.parts[:-1]
        if part.lower() not in {"images", "image", "imgs", "raw", "data", "labelled", "labeled"}
    ]
    if dirs:
        return dirs[0]
    return "vessel"


def load_mavecodd(
    root: str | Path,
    *,
    qualitative_only: bool = True,
    for_metric_table: bool = False,
) -> list[Sample]:
    entry = get_dataset("mavecodd")
    if not entry.qualitative_only:
        raise QualitativeOnlyError("MaVeCoDD registry entry must be qualitative_only=True.")
    if not qualitative_only:
        raise QualitativeOnlyError(
            "MaVeCoDD is qualitative_only=True; it cannot be loaded as a metric dataset."
        )
    if for_metric_table:
        raise QualitativeOnlyError(
            "Dataset 'mavecodd' is qualitative_only=True and cannot enter a metric table."
        )
    root = ensure_dataset_available("mavecodd", root)
    if root.is_file():
        root = root.parent
    metadata = load_metadata_index(root)
    samples: list[Sample] = []
    for img_path in iter_image_paths(root):
        rel = img_path.relative_to(root)
        row = lookup_metadata(metadata, rel) or {}
        group = _group_id(rel, row)
        meta: dict[str, Any] = {
            "sample_id": str(rel).replace("\\", "/"),
            "qualitative_only": True,
            "metric_eligible": False,
            "confounds": "camera, resolution, vessel, site, lighting",
            "positive_definition": "corroded and/or could produce rust",
            "label_standard": entry.label_standard,
            "site": _pick(row, "site", "site_id"),
            "vessel": _pick(row, "vessel", "vessel_id"),
            "roi": _pick(row, "roi", "box", "bbox"),
        }
        samples.append(
            Sample(
                image=str(img_path),
                mask=None,
                labels={},
                group_id=group,
                dataset_id="mavecodd",
                meta=meta,
                sample_id=str(rel).replace("\\", "/"),
                label_standard=entry.label_standard,
            )
        )
    return samples


def load(root: str | Path, *, qualitative_only: bool = True, for_metric_table: bool = False) -> list[Sample]:
    return load_mavecodd(root, qualitative_only=qualitative_only, for_metric_table=for_metric_table)
