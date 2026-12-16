"""VT Corrosion CS loader (AASHTO/BIRM 4-level ordinal condition states).

The published split (396/44) is random and leaks near-duplicates.  This loader
groups samples by source structural detail (source report/detail) so the
manifest produced by ``cgl splits make`` is a grouped re-split.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from cgl.data.errors import DatasetNotAvailable  # noqa: F401  (re-export for callers)
from cgl.data.loaders._common import (
    ensure_dataset_available,
    find_mask,
    iter_image_paths,
    load_metadata_index,
    lookup_metadata,
    match_condition,
)
from cgl.data.registry import VT_LABEL_STANDARD, RegistryError, get_dataset
from cgl.data.sample import Sample
from cgl.splits.group_split import resolve_group_id

_CONDITIONS = ("good", "fair", "poor", "severe")
_ORDINAL = {"good": 0, "fair": 1, "poor": 2, "severe": 3}
_SPLIT_DIRS = {"train", "training", "test", "testing", "val", "valid", "validation"}


def _vt_entry():
    entry = get_dataset("vt")
    if entry.label_standard != VT_LABEL_STANDARD or "ISO" in entry.label_standard.upper():
        raise RegistryError(
            "VT label_standard must be 'AASHTO/BIRM' and must not be ISO. "
            f"Registry has {entry.label_standard!r}; refusing to load."
        )
    return entry


def _structural_detail_from_path(rel: Path) -> tuple[str | None, str | None, str | None]:
    """Return (source_report, detail_id, published_split) from path parts."""
    dirs = list(rel.parts[:-1])
    published = None
    meaningful: list[str] = []
    for part in dirs:
        low = part.lower()
        if low in _SPLIT_DIRS:
            published = low
            continue
        if low in {"images", "image", "imgs", "raw", "data", "dataset"}:
            continue
        meaningful.append(part)
    if len(meaningful) >= 2:
        return meaningful[-2], meaningful[-1], published
    if len(meaningful) == 1:
        return meaningful[0], None, published
    return None, None, published


def _structural_detail_from_stem(stem: str, condition: str | None) -> tuple[str | None, str | None]:
    """Best-effort parse of flat VT filenames into (report, detail)."""
    tokens = [t for t in stem.replace("-", "_").split("_") if t]
    if condition:
        kept: list[str] = []
        for token in tokens:
            if token.lower() == condition:
                break
            kept.append(token)
        tokens = kept
    if len(tokens) >= 2 and tokens[-1].isdigit():
        tokens = tokens[:-1]
    if len(tokens) >= 2:
        return tokens[0], "_".join(tokens[1:])
    if len(tokens) == 1:
        return tokens[0], None
    return None, None


def _pick(value: Any, *keys: str) -> Any:
    if not isinstance(value, dict):
        return None
    for key in keys:
        if value.get(key) not in (None, ""):
            return value[key]
    return None


def load_vt(root: str | Path) -> list[Sample]:
    entry = _vt_entry()
    root = ensure_dataset_available("vt", root)
    if root.is_file():
        root = root.parent
    metadata = load_metadata_index(root)
    samples: list[Sample] = []

    for img_path in iter_image_paths(root):
        rel = img_path.relative_to(root)
        row = lookup_metadata(metadata, rel) or {}
        condition = match_condition(_pick(row, "condition"), _CONDITIONS)
        if condition is None:
            # Look in directory names and filename tokens for a condition state.
            for part in [*rel.parts[:-1], rel.stem]:
                condition = match_condition(part, _CONDITIONS)
                if condition:
                    break

        report = _pick(row, "source_report")
        detail = _pick(row, "detail_id")
        explicit_group = _pick(row, "group_id")

        path_report, path_detail, published_dir = _structural_detail_from_path(rel)
        if report is None:
            report = path_report
        if detail is None:
            detail = path_detail
        if report is None and detail is None:
            stem_report, stem_detail = _structural_detail_from_stem(rel.stem, condition)
            report = report or stem_report
            detail = detail or stem_detail

        published_split = _pick(row, "published_split")
        if not published_split and published_dir:
            published_split = "test" if published_dir.startswith("test") else "train"
        if not published_split and entry.published_split:
            # Published split info is not encoded in filenames; record the correction note.
            published_split = None

        if explicit_group:
            group_id = str(explicit_group)
        elif detail and report:
            group_id = f"{report}/{detail}"
        elif detail:
            group_id = str(detail)
        elif report:
            group_id = str(report)
        else:
            group_id = ""

        meta: dict[str, Any] = {
            "sample_id": str(rel).replace("\\", "/"),
            "source_report": report,
            "detail_id": detail,
            "structural_detail": detail if detail is not None else report,
            "published_split_is_random": True,
            "published_split": published_split,
            "label_standard": entry.label_standard,
            "condition_state": condition,
        }
        mask_path = find_mask(img_path, root, row)
        labels: dict[str, Any] = {"label_standard": entry.label_standard}
        if condition is not None:
            labels["condition"] = condition
            labels["condition_state"] = condition
            labels["ordinal"] = _ORDINAL[condition]

        sample = Sample(
            image=str(img_path),
            mask=str(mask_path) if mask_path else None,
            labels=labels,
            group_id=group_id,
            dataset_id="vt",
            meta=meta,
            sample_id=str(rel).replace("\\", "/"),
            label_standard=entry.label_standard,
        )
        if not sample.group_id:
            sample.group_id = resolve_group_id(sample)
        samples.append(sample)
    return samples


def load(root: str | Path) -> list[Sample]:
    return load_vt(root)
