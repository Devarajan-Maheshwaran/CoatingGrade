"""Group-level splitter with immutable JSON manifests.

Splits are always by ``group_id``.  Training reads only the manifest; it never
recomputes splits from images.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

REQUIRED_SPLITS = ("train", "calibration", "test")


def resolve_group_id(sample: Any) -> str:
    """Resolution order: explicit field -> source report/detail -> panel/coating -> hash."""
    gid = getattr(sample, "group_id", "") or ""
    if gid:
        return str(gid)
    meta = getattr(sample, "meta", {}) or {}
    for key in ("source_report", "detail_id", "panel_id", "coating_id"):
        if meta.get(key):
            return str(meta[key])
    # fallback: log via meta and hash the sample id
    sid = str(getattr(sample, "sample_id", "") or meta.get("sample_id", ""))
    digest = hashlib.sha256(sid.encode("utf-8")).hexdigest()[:16]
    if isinstance(meta, dict):
        meta["group_id_fallback_hash"] = digest
    return f"hash:{digest}"


@dataclass
class SplitManifest:
    dataset_id: str
    seed: int
    ratios: tuple[float, ...]
    splits: dict[str, dict[str, list[str]]]
    group_to_split: dict[str, str] = field(default_factory=dict)
    shifts: dict[str, dict[str, Any]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    version: int = 1

    def hash(self) -> str:
        payload = self.to_dict()
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SplitManifest":
        return cls(
            dataset_id=data["dataset_id"],
            seed=int(data["seed"]),
            ratios=tuple(data.get("ratios", ())),
            splits=data["splits"],
            group_to_split=data.get("group_to_split", {}),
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
            existing_hash = existing.get("manifest_hash")
            if existing_hash != payload["manifest_hash"] and existing.get("manifest_hash") != self.hash():
                # compare content without the hash field too
                existing.pop("manifest_hash", None)
                if existing != self.to_dict():
                    raise FileExistsError(f"Refusing to overwrite immutable manifest: {out}")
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
    for i, s in enumerate(samples):
        gid = resolve_group_id(s)
        sid = str(getattr(s, "sample_id", "") or f"sample_{i}")
        group_to_images.setdefault(gid, []).append(sid)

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

    splits: dict[str, dict[str, list[str]]] = {}
    group_to_split: dict[str, str] = {}
    for name, glist in (
        ("train", train_groups),
        ("calibration", cal_groups),
        ("test", test_groups),
    ):
        img_list: list[str] = []
        for g in glist:
            group_to_split[g] = name
            img_list.extend(sorted(group_to_images[g]))
        splits[name] = {"groups": sorted(glist), "images": sorted(img_list)}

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

    return SplitManifest(
        dataset_id=str(dataset_id),
        seed=int(seed),
        ratios=tuple(float(r) for r in ratios),
        splits=splits,
        group_to_split=group_to_split,
        shifts=shifts,
        notes=list(notes or []),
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
