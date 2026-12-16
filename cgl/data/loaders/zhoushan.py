"""Zhoushan loader: defaults to unaugmented images only.

Augmented variants are a leakage trap.  Access requires explicit
``allow_augmented=True`` and is refused in eval/calibration contexts.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from cgl.data.errors import DatasetNotAvailable  # noqa: F401  (re-export for callers)
from cgl.data.loaders._common import (
    ensure_dataset_available,
    find_mask,
    iter_image_paths,
    load_metadata_index,
    lookup_metadata,
    parse_bool,
)
from cgl.data.registry import get_dataset
from cgl.data.sample import Sample

_AUG_TOKEN_RE = re.compile(r"(^|[_\-.])aug(ment(ed)?)?([_\-.0-9]|$)", re.IGNORECASE)
_AUG_SUFFIX_RE = re.compile(r"(?i)[_\-.](aug|augment|augmented)([_\-.0-9]*)$")
_EVAL_CONTEXTS = {"eval", "evaluation", "calibration", "cal", "test"}


def _pick(value: Any, *keys: str) -> Any:
    if not isinstance(value, dict):
        return None
    for key in keys:
        if value.get(key) not in (None, ""):
            return value[key]
    return None


def _is_augmented(rel: Path, row: dict[str, Any]) -> bool:
    flag = _pick(row, "augmented")
    if flag is not None:
        return parse_bool(flag)
    for part in rel.parts:
        stem = Path(part).stem if part == rel.name else part
        if _AUG_TOKEN_RE.search(stem):
            return True
    return False


def _base_stem(stem: str) -> str:
    return _AUG_SUFFIX_RE.sub("", stem)


def _group_id(rel: Path, row: dict[str, Any], is_aug: bool) -> str:
    explicit = _pick(row, "group_id")
    if explicit:
        return str(explicit)
    panel = _pick(row, "panel_id", "coating_id", "coupon_id")
    if panel:
        return str(panel)
    report = _pick(row, "source_report")
    detail = _pick(row, "detail_id")
    if detail and report:
        return f"{report}/{detail}"
    if detail:
        return str(detail)
    if report:
        return str(report)
    dirs = [
        part
        for part in rel.parts[:-1]
        if part.lower() not in {"images", "image", "imgs", "raw", "data", "train", "test", "augmented", "aug"}
    ]
    if dirs:
        return "/".join(dirs[-2:])
    stem = _base_stem(rel.stem) if is_aug else rel.stem
    if "_" in stem:
        return stem.split("_")[0]
    return stem


class ZhoushanLoader:
    dataset_id = "zhoushan"

    def __init__(self, root: str | Path, *, allow_augmented: bool = False, context: str = "train"):
        self.context = (context or "train").strip().lower()
        if allow_augmented and self.context in _EVAL_CONTEXTS:
            raise ValueError(
                "Augmented Zhoushan images are not allowed in eval or calibration contexts. "
                f"Got context={context!r}. Use unaugmented images only."
            )
        self.root = Path(root)
        self.allow_augmented = bool(allow_augmented)

    def load(self) -> list[Sample]:
        entry = get_dataset("zhoushan")
        root = ensure_dataset_available("zhoushan", self.root)
        if root.is_file():
            root = root.parent
        metadata = load_metadata_index(root)
        samples: list[Sample] = []
        for img_path in iter_image_paths(root):
            rel = img_path.relative_to(root)
            row = lookup_metadata(metadata, rel) or {}
            is_aug = _is_augmented(rel, row)
            if is_aug and not self.allow_augmented:
                continue
            group = _group_id(rel, row, is_aug)
            augmented_of = _pick(row, "augmented_of")
            if is_aug and augmented_of is None:
                augmented_of = _base_stem(rel.stem)
            mask_path = find_mask(img_path, root, row)
            meta: dict[str, Any] = {
                "sample_id": str(rel).replace("\\", "/"),
                "augmented": is_aug,
                "augmented_of": str(augmented_of) if augmented_of else None,
                "panel_id": group,
                "coating_system": _pick(row, "coating_system"),
                "exposure_months": _pick(row, "exposure_months"),
                "exposure_zone": _pick(row, "exposure_zone"),
                "label_standard": entry.label_standard,
                "allow_augmented": self.allow_augmented,
                "context": self.context,
            }
            labels: dict[str, Any] = {"label_standard": entry.label_standard}
            samples.append(
                Sample(
                    image=str(img_path),
                    mask=str(mask_path) if mask_path else None,
                    labels=labels,
                    group_id=group,
                    dataset_id="zhoushan",
                    meta=meta,
                    sample_id=str(rel).replace("\\", "/"),
                    label_standard=entry.label_standard,
                )
            )
        return samples


def load(root: str | Path, *, allow_augmented: bool = False, context: str = "train") -> list[Sample]:
    return ZhoushanLoader(root, allow_augmented=allow_augmented, context=context).load()


load_zhoushan = load
