"""Group-level splitter with immutable JSON manifests.

Splits are always by ``group_id``.  Training reads only the manifest; it never
recomputes splits from images.

``group_id`` resolution order (FR-S-1):
explicit field -> source report/detail -> panel/coating id -> image hash fallback
(logged loudly).
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

REQUIRED_SPLITS = ("train", "calibration", "test")
LOGGER = logging.getLogger(__name__)

_SOURCE_KEYS = (
    "source_report",
    "report_id",
    "report",
    "source_detail",
    "detail_id",
    "structural_detail",
    "detail",
)
_PANEL_KEYS = (
    "panel_id",
    "panel",
    "coating_id",
    "coating",
    "coupon_id",
    "coupon",
)


def _image_hash(image: Any) -> str:
    """Stable sha256 of image content (or its path/sample id when unavailable)."""
    h = hashlib.sha256()
    if isinstance(image, (str, Path)):
        path = Path(image)
        if path.is_file():
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            return h.hexdigest()[:16]
        h.update(str(image).encode("utf-8"))
        return h.hexdigest()[:16]
    if isinstance(image, (bytes, bytearray, memoryview)):
        h.update(bytes(image))
        return h.hexdigest()[:16]
    if image is not None and hasattr(image, "tobytes"):
        try:
            arr = image
            shape = getattr(arr, "shape", None)
            if shape is not None:
                h.update(str(tuple(shape)).encode("utf-8"))
            h.update(arr.tobytes())
            return h.hexdigest()[:16]
        except Exception:
            pass
    h.update(repr(image).encode("utf-8", errors="replace"))
    return h.hexdigest()[:16]


def resolve_group_id(sample: Any) -> str:
    """Resolve a group id using the FR-S-1 order.

    1. explicit ``sample.group_id`` field
    2. source report/detail fields in ``sample.meta``
    3. panel/coating id fields in ``sample.meta``
    4. sha256 image hash fallback (logged, never silent)
    """
    meta_obj = getattr(sample, "meta", None)
    meta = meta_obj if isinstance(meta_obj, dict) else {}
    gid = getattr(sample, "group_id", "") or ""
    if str(gid).strip():
        if isinstance(meta, dict):
            meta.setdefault("group_id_resolution", "explicit")
        return str(gid)

    for key in _SOURCE_KEYS:
        value = meta.get(key)
        if value is not None and str(value).strip():
            if isinstance(meta, dict):
                meta["group_id_resolution"] = "source_report_detail"
                meta["group_id_source_key"] = key
            return str(value)

    for key in _PANEL_KEYS:
        value = meta.get(key)
        if value is not None and str(value).strip():
            if isinstance(meta, dict):
                meta["group_id_resolution"] = "panel_coating"
                meta["group_id_source_key"] = key
            return str(value)

    sid = str(
        getattr(sample, "sample_id", "")
        or (meta.get("sample_id", "") if isinstance(meta, dict) else "")
    )
    image = getattr(sample, "image", None)
    digest = _image_hash(image if image is not None else sid)
    if not digest:
        digest = hashlib.sha256(sid.encode("utf-8")).hexdigest()[:16]
    resolved = f"hash:{digest}"
    if isinstance(meta, dict):
        meta["group_id_fallback_hash"] = digest
        meta["group_id_resolution"] = "image_hash"
    LOGGER.warning(
        "Group id fallback to image hash for sample %r: %s (no explicit/report/panel id)",
        sid or "<unknown>",
        resolved,
    )
    return resolved


@dataclass
class SplitManifest:
    dataset_id: str
    seed: int
    ratios: tuple[float, ...]
    splits: dict[str, dict[str, Any]]
    group_to_split: dict[str, str] = field(default_factory=dict)
    image_to_group: dict[str, str] = field(default_factory=dict)
    shifts: dict[str, dict[str, Any]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    version: int = 1

    @property
    def effective_n(self) -> int:
        """Effective sample size = number of distinct GROUPS across all splits."""
        groups: set[str] = set()
        for split in REQUIRED_SPLITS:
            if split in self.splits:
                groups.update(self.splits[split].get("groups", []))
        return len(groups)

    @property
    def effective_n_by_split(self) -> dict[str, int]:
        return {
            split: len(set(self.splits.get(split, {}).get("groups", [])))
            for split in REQUIRED_SPLITS
        }

    def hash(self) -> str:
        payload = self.to_dict()
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # Per-split counts are explicit in the manifest.
        for split, block in data.get("splits", {}).items():
            block["n_groups"] = len(block.get("groups", []))
            block["n_images"] = len(block.get("images", []))
            block["effective_n"] = block["n_groups"]
        data["effective_n"] = self.effective_n
        data["effective_n_groups"] = self.effective_n
        data["effective_n_by_split"] = self.effective_n_by_split
        data["effective_n_unit"] = "group"
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SplitManifest":
        splits = data["splits"]
        return cls(
            dataset_id=data["dataset_id"],
            seed=int(data["seed"]),
            ratios=tuple(data.get("ratios", ())),
            splits=splits,
            group_to_split=data.get("group_to_split", {}),
            image_to_group=data.get("image_to_group", {}),
            shifts=data.get("shifts", {}),
            notes=list(data.get("notes", [])),
            version=int(data.get("version", 1)),
        )

    def write(self, path: str | Path) -> Path:
        """Write immutable manifest.  Never overwrite different content."""
        out = Path(path)
        payload = self.to_dict()
        payload["manifest_hash"] = self.hash()
        text = json.dumps(payload, indent=2, sort_keys=True)
        if out.exists():
            existing = json.loads(out.read_text(encoding="utf-8"))
            existing.pop("manifest_hash", None)
            canonical = json.loads(json.dumps(self.to_dict(), sort_keys=True))
            if existing != canonical:
                raise FileExistsError(
                    f"Refusing to overwrite immutable manifest with different content: {out}"
                )
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        return out

    def groups(self, split: str) -> list[str]:
        return list(self.splits[split]["groups"])

    def images(self, split: str) -> list[str]:
        return list(self.splits[split]["images"])


def load_manifest(path: str | Path) -> SplitManifest:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    data.pop("manifest_hash", None)
    return SplitManifest.from_dict(data)


def make_group_split(
    samples: Iterable[Any],
    *,
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 0,
    dataset_id: str | None = None,
    shift_exclusions: dict[str, dict[str, Any]] | None = None,
    notes: list[str] | None = None,
) -> SplitManifest:
    """Create a three-way train/calibration/test split over disjoint groups."""
    samples = list(samples)
    if len(ratios) != 3:
        raise ValueError("ratios must have three entries: train, calibration, test")
    if abs(sum(ratios) - 1.0) > 1e-6 or any(r < 0 for r in ratios):
        raise ValueError(f"ratios must be non-negative and sum to 1, got {ratios}")

    group_to_images: dict[str, list[str]] = {}
    image_to_group: dict[str, str] = {}
    fallback_groups = 0
    for i, s in enumerate(samples):
        gid = resolve_group_id(s)
        sid = str(getattr(s, "sample_id", "") or f"sample_{i}")
        group_to_images.setdefault(gid, []).append(sid)
        image_to_group[sid] = gid
        meta = getattr(s, "meta", {}) or {}
        if isinstance(meta, dict) and meta.get("group_id_resolution") == "image_hash":
            fallback_groups += 1

    groups = sorted(group_to_images)
    if len(groups) < 3:
        raise ValueError(
            f"Need at least 3 groups for a disjoint train/calibration/test split, got {len(groups)}."
        )
    if dataset_id is None:
        ds = {getattr(s, "dataset_id", "") for s in samples}
        dataset_id = next(iter(ds)) if len(ds) == 1 else "unknown"

    rng = random.Random(seed)
    shuffled = list(groups)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = max(1, int(round(ratios[0] * n)))
    n_cal = max(1, int(round(ratios[1] * n)))
    if n_train + n_cal >= n:
        n_cal = max(1, n - n_train - 1)
        if n_train + n_cal >= n:
            n_train = max(1, n - n_cal - 1)
    train_groups = sorted(shuffled[:n_train])
    cal_groups = sorted(shuffled[n_train : n_train + n_cal])
    test_groups = sorted(shuffled[n_train + n_cal :])

    split_groups: dict[str, list[str]] = {
        "train": train_groups,
        "calibration": cal_groups,
        "test": test_groups,
    }
    splits: dict[str, dict[str, Any]] = {}
    group_to_split: dict[str, str] = {}
    for name, glist in split_groups.items():
        img_list: list[str] = []
        for g in glist:
            group_to_split[g] = name
            img_list.extend(sorted(group_to_images[g]))
        splits[name] = {
            "groups": sorted(glist),
            "images": sorted(img_list),
            "n_groups": len(glist),
            "n_images": len(img_list),
            "effective_n": len(glist),
        }

    shifts: dict[str, dict[str, Any]] = {}
    if shift_exclusions:
        for shift_name, spec in shift_exclusions.items():
            excluded_groups = sorted(set(spec.get("excluded_groups", [])))
            unknown = [g for g in excluded_groups if g not in group_to_images]
            if unknown:
                raise ValueError(f"Shift {shift_name} excludes unknown groups: {unknown}")
            excluded_from = list(spec.get("excluded_from", ["train", "calibration"]))
            # A shift exclusion must be group-level: no partial group removal.
            shifts[shift_name] = {
                "excluded_groups": excluded_groups,
                "excluded_from": excluded_from,
                "condition_key": spec.get("condition_key"),
                "heldout_values": spec.get("heldout_values", []),
            }

    manifest_notes = list(notes or [])
    if fallback_groups:
        manifest_notes.append(
            f"{fallback_groups} sample(s) used the logged image-hash group_id fallback."
        )

    return SplitManifest(
        dataset_id=str(dataset_id),
        seed=int(seed),
        ratios=tuple(float(r) for r in ratios),
        splits=splits,
        group_to_split=group_to_split,
        image_to_group=image_to_group,
        shifts=shifts,
        notes=manifest_notes,
    )


def make_shift_exclusions(samples: Iterable[Any], condition_key: str, heldout_values: Iterable[Any]) -> dict[str, Any]:
    """Build a group-level exclusion spec for a named shift condition."""
    held = set(heldout_values)
    samples = list(samples)
    excluded = sorted(
        {resolve_group_id(s) for s in samples if (getattr(s, "meta", {}) or {}).get(condition_key) in held}
    )
    return {
        "excluded_groups": excluded,
        "excluded_from": ["train", "calibration"],
        "condition_key": condition_key,
        "heldout_values": sorted(str(v) for v in held),
    }
