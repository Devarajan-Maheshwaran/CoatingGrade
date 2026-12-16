"""Shared loader helpers.  Loaders never read tests/fixtures."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Iterable

from cgl.data.errors import DatasetNotAvailable
from cgl.data.registry import DatasetEntry, get_dataset

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MASK_EXTENSIONS = (".png", ".tif", ".tiff", ".bmp")

_MASK_SUFFIX_RE = re.compile(r"(^|[_\-.])masks?$|(^|[_\-.])labels?$", re.IGNORECASE)
_MASK_DIRS = {"mask", "masks", "label", "labels", "annotation", "annotations", "seg", "segs"}


def ensure_dataset_available(
    dataset_id: str,
    root: str | Path,
    *,
    require_images: bool = True,
) -> Path:
    entry = get_dataset(dataset_id)
    root = Path(root)
    if not root.exists():
        raise DatasetNotAvailable(
            dataset_id,
            str(root),
            download_url=entry.download_url,
            doi=entry.doi,
            instructions=entry.download_instructions or entry.notes,
            reason="expected path does not exist",
        )
    if root.is_file():
        return root
    if require_images and not any(iter_image_paths(root)):
        raise DatasetNotAvailable(
            dataset_id,
            str(root),
            download_url=entry.download_url,
            doi=entry.doi,
            instructions=entry.download_instructions or entry.notes,
            reason="no image files found under expected path",
        )
    return root


def is_mask_path(path: Path) -> bool:
    if any(part.lower() in _MASK_DIRS for part in path.parts[:-1]):
        return True
    stem = path.stem.lower()
    if _MASK_SUFFIX_RE.search(stem):
        return True
    if stem.endswith("_mask") or stem.endswith("-mask") or stem.endswith("_label"):
        return True
    return False


def iter_image_paths(root: Path, *, include_masks: bool = False) -> list[Path]:
    paths = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if not include_masks and is_mask_path(p):
            continue
        paths.append(p)
    return paths


def normalize_key(value: str) -> str:
    return value.replace("\\", "/").strip().lower()


def _alias_lookup(row: dict[str, Any], aliases: Iterable[str]) -> Any:
    lower = {normalize_key(str(k)): v for k, v in row.items()}
    for alias in aliases:
        if alias in lower and lower[alias] not in (None, ""):
            return lower[alias]
    return None


_FILENAME_KEYS = (
    "filename",
    "file_name",
    "file",
    "image",
    "image_path",
    "image_name",
    "path",
    "relative_path",
    "name",
)
_GROUP_KEYS = ("group_id", "group", "source_group")
_SOURCE_REPORT_KEYS = ("source_report", "report_id", "report", "inspection_report")
_DETAIL_KEYS = (
    "detail_id",
    "source_detail",
    "structural_detail",
    "structural_detail_id",
    "detail",
)
_PANEL_KEYS = ("panel_id", "panel", "coating_id", "coating", "coupon_id", "coupon")
_LABEL_KEYS = ("condition", "condition_state", "state", "label", "class", "grade")
_MASK_KEYS = ("mask", "mask_path", "mask_file", "segmentation")
_AUG_KEYS = ("augmented", "is_augmented", "augmentation")
_AUG_OF_KEYS = ("augmented_of", "original_id", "source_image", "base_id")


def _row_to_meta(row: dict[str, Any]) -> dict[str, Any] | None:
    filename = _alias_lookup(row, _FILENAME_KEYS)
    if filename is None:
        return None
    meta: dict[str, Any] = {"filename": str(filename)}
    for out_key, aliases in (
        ("group_id", _GROUP_KEYS),
        ("source_report", _SOURCE_REPORT_KEYS),
        ("detail_id", _DETAIL_KEYS),
        ("panel_id", _PANEL_KEYS),
        ("condition", _LABEL_KEYS),
        ("mask", _MASK_KEYS),
        ("augmented", _AUG_KEYS),
        ("augmented_of", _AUG_OF_KEYS),
    ):
        value = _alias_lookup(row, aliases)
        if value is not None:
            meta[out_key] = value
    return meta


def _iter_rows_from_file(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            with open(path, newline="", encoding="utf-8-sig") as f:
                return [dict(r) for r in csv.DictReader(f)]
        if suffix == ".jsonl":
            rows = []
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        rows.append(obj)
            return rows
        if suffix == ".json":
            obj = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(obj, list):
                return [r for r in obj if isinstance(r, dict)]
            if isinstance(obj, dict):
                for key in ("images", "items", "annotations", "data", "samples", "records"):
                    value = obj.get(key)
                    if isinstance(value, list):
                        return [r for r in value if isinstance(r, dict)]
                # mapping filename -> fields
                rows = []
                for k, v in obj.items():
                    if isinstance(v, dict):
                        r = dict(v)
                        r.setdefault("filename", k)
                        rows.append(r)
                return rows
    except Exception:
        return []
    return []


def load_metadata_index(root: Path) -> dict[str, dict[str, Any]]:
    """Load optional metadata CSV/JSON files; key rows by path, basename and stem.

    The lookup is optional.  If no metadata is present, loaders derive group ids
    from directory structure or filename tokens.
    """
    index: dict[str, dict[str, Any]] = {}
    candidates = [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in {".csv", ".json", ".jsonl"}
        and p.name.lower() not in {"package.json"}
        and "mask" not in p.name.lower()
    ]
    for candidate in candidates:
        for row in _iter_rows_from_file(candidate):
            meta = _row_to_meta(row)
            if meta is None:
                continue
            fname = normalize_key(meta["filename"])
            keys = {fname, Path(fname).name, Path(fname).stem}
            for key in keys:
                if key:
                    index[key] = meta
    return index


def lookup_metadata(index: dict[str, dict[str, Any]], rel: Path) -> dict[str, Any] | None:
    rel_key = normalize_key(str(rel))
    for key in (rel_key, Path(rel_key).name, Path(rel_key).stem):
        if key in index:
            return index[key]
    return None


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "augmented", "aug"}


def parse_bool(value: Any) -> bool:
    return _coerce_bool(value)


def find_mask(image_path: Path, root: Path, meta: dict[str, Any] | None = None) -> Path | None:
    if meta and meta.get("mask"):
        candidate = Path(str(meta["mask"]))
        if not candidate.is_absolute():
            candidate = root / candidate
        if candidate.exists():
            return candidate
    rel = image_path.relative_to(root) if root in image_path.parents else Path(image_path.name)
    candidates: list[Path] = []
    for ext in MASK_EXTENSIONS:
        candidates.append(image_path.with_name(image_path.stem + "_mask" + ext))
        candidates.append(image_path.with_name(image_path.stem + "_label" + ext))
        candidates.append(root / "masks" / rel.with_suffix(ext))
        candidates.append(root / "masks" / (image_path.stem + ext))
        candidates.append(root / "labels" / rel.with_suffix(ext))
        candidates.append(root / "labels" / (image_path.stem + ext))
    for candidate in candidates:
        if candidate.exists() and candidate != image_path:
            return candidate
    return None


def match_condition(value: Any, allowed: Iterable[str] = ("good", "fair", "poor", "severe")) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    allowed_set = {a.lower() for a in allowed}
    if text in allowed_set:
        return text
    for token in re.split(r"[^a-z]+", text):
        if token in allowed_set:
            return token
    return None


def entry_label_standard(entry: DatasetEntry) -> str:
    return entry.label_standard
