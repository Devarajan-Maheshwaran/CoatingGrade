"""ICD-4 loader: coating-line defect segmentation proxy only."""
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
from cgl.data.registry import get_dataset
from cgl.data.sample import Sample

_DEFECT_CLASSES = ("arc_damage", "unplated", "crack", "wrinkle")


def _pick(value: Any, *keys: str) -> Any:
    if not isinstance(value, dict):
        return None
    for key in keys:
        if value.get(key) not in (None, ""):
            return value[key]
    return None


def _group_id(rel: Path, row: dict[str, Any]) -> str:
    explicit = _pick(row, "group_id", "panel_id", "coating_id")
    if explicit:
        return str(explicit)
    source = _pick(row, "source_report", "detail_id")
    if source:
        return str(source)
    dirs = [
        part
        for part in rel.parts[:-1]
        if part.lower() not in {"images", "image", "imgs", "raw", "data", "train", "test", "val"}
    ]
    if dirs:
        return "/".join(dirs[-2:])
    tokens = [t for t in rel.stem.replace("-", "_").split("_") if t]
    if len(tokens) >= 2 and tokens[-1].isdigit():
        tokens = tokens[:-1]
    return tokens[0] if tokens else "line"


def load_icd4(root: str | Path) -> list[Sample]:
    entry = get_dataset("icd4")
    root = ensure_dataset_available("icd4", root)
    if root.is_file():
        root = root.parent
    metadata = load_metadata_index(root)
    samples: list[Sample] = []
    for img_path in iter_image_paths(root):
        rel = img_path.relative_to(root)
        row = lookup_metadata(metadata, rel) or {}
        defect = match_condition(_pick(row, "condition"), _DEFECT_CLASSES)
        if defect is None:
            for part in [*rel.parts[:-1], rel.stem]:
                defect = match_condition(part, _DEFECT_CLASSES)
                if defect:
                    break
        group = _group_id(rel, row)
        mask_path = find_mask(img_path, root, row)
        labels: dict[str, Any] = {"label_standard": entry.label_standard}
        if defect:
            labels["defect_class"] = defect
        meta: dict[str, Any] = {
            "sample_id": str(rel).replace("\\", "/"),
            "source_report": _pick(row, "source_report"),
            "detail_id": _pick(row, "detail_id"),
            "panel_id": group,
            "label_standard": entry.label_standard,
            "defect_class": defect,
        }
        samples.append(
            Sample(
                image=str(img_path),
                mask=str(mask_path) if mask_path else None,
                labels=labels,
                group_id=group,
                dataset_id="icd4",
                meta=meta,
                sample_id=str(rel).replace("\\", "/"),
                label_standard=entry.label_standard,
            )
        )
    return samples


def load(root: str | Path) -> list[Sample]:
    return load_icd4(root)
