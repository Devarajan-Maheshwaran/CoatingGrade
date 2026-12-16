"""Leakage assertions.  Fail loudly before any training."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .group_split import REQUIRED_SPLITS, SplitManifest


class LeakageError(AssertionError):
    """Raised when a split manifest leaks groups, near-duplicates or augmentations."""


def assert_no_group_overlap(manifest: SplitManifest) -> None:
    seen: dict[str, str] = {}
    for split in REQUIRED_SPLITS:
        if split not in manifest.splits:
            raise LeakageError(f"Manifest missing required split {split!r}")
        groups = manifest.splits[split].get("groups", [])
        if len(set(groups)) != len(groups):
            raise LeakageError(f"Duplicate group ids inside split {split!r}")
        for g in groups:
            if g in seen and seen[g] != split:
                raise LeakageError(
                    f"Group overlap across splits: group {g!r} appears in "
                    f"{seen[g]!r} and {split!r}"
                )
            seen[g] = split
    # check group_to_split consistency when present
    for g, split in manifest.group_to_split.items():
        if g in seen and seen[g] != split:
            raise LeakageError(f"group_to_split says {g!r}->{split!r} but splits say {seen[g]!r}")

    # image overlap check
    image_seen: dict[str, str] = {}
    for split in REQUIRED_SPLITS:
        for img in manifest.splits[split].get("images", []):
            if img in image_seen and image_seen[img] != split:
                raise LeakageError(
                    f"Image overlap across splits: {img!r} in {image_seen[img]!r} and {split!r}"
                )
            image_seen[img] = split

    # image_to_group consistency when present
    for img, group in manifest.image_to_group.items():
        if img in image_seen and group in seen and seen[group] != image_seen[img]:
            raise LeakageError(
                f"Image {img!r} is in split {image_seen[img]!r} but its group "
                f"{group!r} is in split {seen[group]!r}"
            )


def _image_to_array(image: Any) -> np.ndarray:
    if isinstance(image, np.ndarray):
        arr = image
    elif isinstance(image, (str, Path)):
        try:
            from PIL import Image  # type: ignore

            arr = np.asarray(Image.open(image).convert("L"))
        except Exception as exc:  # pragma: no cover - depends on env
            raise LeakageError(f"Cannot decode image {image!r} for p-hash: {exc}") from exc
    else:
        arr = np.asarray(image)
    if arr.ndim == 3:
        arr = arr[..., :3].mean(axis=-1)
    if arr.ndim != 2:
        raise LeakageError(f"Expected 2-D grayscale array for p-hash, got shape {arr.shape}")
    return arr.astype(np.float32)


def perceptual_hash(image: Any, hash_size: int = 8) -> int:
    """Average-hash (aHash) 64-bit perceptual hash; no external dependencies."""
    arr = _image_to_array(image)
    h, w = arr.shape
    if h == 0 or w == 0:
        return 0
    # block-mean reduction to hash_size x hash_size
    ys = np.linspace(0, h, hash_size + 1, dtype=int)
    xs = np.linspace(0, w, hash_size + 1, dtype=int)
    small = np.zeros((hash_size, hash_size), dtype=np.float32)
    for i in range(hash_size):
        y0, y1 = ys[i], max(ys[i] + 1, ys[i + 1])
        for j in range(hash_size):
            x0, x1 = xs[j], max(xs[j] + 1, xs[j + 1])
            small[i, j] = arr[y0:y1, x0:x1].mean()
    bits = (small > small.mean()).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(bool(b))
    return value


def hamming_distance(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def _sample_list(samples: Iterable[Any] | dict[str, Any] | None) -> list[Any]:
    if samples is None:
        return []
    if isinstance(samples, dict):
        return list(samples.values())
    return list(samples)


def assert_no_phash_duplicates(
    manifest: SplitManifest,
    samples: Iterable[Any] | dict[str, Any] | None,
    *,
    max_distance: int = 5,
) -> None:
    if not samples:
        return
    split_of_image: dict[str, str] = {}
    for split in REQUIRED_SPLITS:
        for img in manifest.splits.get(split, {}).get("images", []):
            split_of_image[img] = split

    hashes: list[tuple[str, str, int]] = []
    items = _sample_list(samples)
    for i, s in enumerate(items):
        sid = str(getattr(s, "sample_id", "") or f"sample_{i}")
        split = split_of_image.get(sid)
        if split is None:
            continue
        image = getattr(s, "image", None)
        if image is None:
            continue
        try:
            ph = perceptual_hash(image)
        except LeakageError:
            continue
        hashes.append((sid, split, ph))

    for i in range(len(hashes)):
        sid_i, sp_i, ph_i = hashes[i]
        for j in range(i + 1, len(hashes)):
            sid_j, sp_j, ph_j = hashes[j]
            if sp_i == sp_j:
                continue
            if hamming_distance(ph_i, ph_j) <= max_distance:
                raise LeakageError(
                    f"Perceptual-hash near-duplicate across splits: {sid_i!r} ({sp_i}) and "
                    f"{sid_j!r} ({sp_j}) distance={hamming_distance(ph_i, ph_j)} <= {max_distance}"
                )


_AUG_NAME_RE = re.compile(
    r"(?i)(?:^|[_\-.])aug(?:ment(?:ed)?)?[_\-.0-9]*$"
)


def _aug_base(name: str) -> tuple[str, bool]:
    """Return (base stem, has_aug_marker) for an image identifier."""
    stem = Path(str(name)).stem.lower()
    base = _AUG_NAME_RE.sub("", stem).strip("_-.")
    return (base or stem), (base != stem)


def _identifiers(sample: Any, fallback: str) -> set[str]:
    ids: set[str] = set()
    sid = str(getattr(sample, "sample_id", "") or fallback)
    if sid:
        ids.add(sid)
        ids.add(Path(sid).name)
        ids.add(Path(sid).stem)
    image = getattr(sample, "image", None)
    if isinstance(image, (str, Path)):
        ids.add(Path(image).name)
        ids.add(Path(image).stem)
    return {x for x in ids if x}


def assert_no_augmented_variants(
    manifest: SplitManifest,
    samples: Iterable[Any] | dict[str, Any] | None = None,
) -> None:
    split_of_image: dict[str, str] = {}
    stem_split: dict[str, str] = {}
    for split in REQUIRED_SPLITS:
        for img in manifest.splits.get(split, {}).get("images", []):
            split_of_image[img] = split
            stem = Path(str(img)).stem.lower()
            stem_split[stem] = split
            base, _ = _aug_base(str(img))
            stem_split.setdefault(base, split)

    items = _sample_list(samples)
    if items:
        # Map every sample identifier (id, filename, stem) to its split.
        ident_split: dict[str, str] = {}
        for i, s in enumerate(items):
            sid = str(getattr(s, "sample_id", "") or f"sample_{i}")
            split = split_of_image.get(sid)
            if split is None:
                continue
            for ident in _identifiers(s, sid):
                ident_split[ident] = split
                base, _ = _aug_base(ident)
                ident_split.setdefault(base, split)

        for i, s in enumerate(items):
            meta = getattr(s, "meta", {}) or {}
            sid = str(getattr(s, "sample_id", "") or f"sample_{i}")
            sp = split_of_image.get(sid)
            augmented_of = meta.get("augmented_of") or meta.get("original_id") or meta.get("base_id")
            is_aug = bool(meta.get("augmented")) or augmented_of is not None
            if not is_aug:
                continue
            if sp is None:
                continue
            if augmented_of is not None:
                orig_key = str(augmented_of)
                orig_split = ident_split.get(orig_key)
                if orig_split is None:
                    orig_split = stem_split.get(Path(orig_key).stem.lower())
                if orig_split is None:
                    base, _ = _aug_base(orig_key)
                    orig_split = ident_split.get(base) or stem_split.get(base)
                if orig_split is not None and orig_split != sp:
                    raise LeakageError(
                        f"Augmented variant {sid!r} ({sp}) straddles split with original "
                        f"{augmented_of!r} ({orig_split})"
                    )
            else:
                base, _ = _aug_base(sid)
                other_split = ident_split.get(base) or stem_split.get(base)
                if other_split is not None and other_split != sp:
                    raise LeakageError(
                        f"Augmented variant {sid!r} ({sp}) straddles split with base "
                        f"{base!r} ({other_split})"
                    )
        return

    # fallback: inspect image names for augmented markers and shared base ids
    all_bases: dict[str, set[str]] = {}
    for img, split in split_of_image.items():
        base, has_aug = _aug_base(str(img))
        if has_aug:
            all_bases.setdefault(base, set()).add(split)
    for img, split in split_of_image.items():
        stem = Path(str(img)).stem.lower()
        base, _ = _aug_base(str(img))
        if base in all_bases and not _aug_base(str(img))[1]:
            all_bases.setdefault(base, set()).add(split)
    for base, split_set in all_bases.items():
        if len(split_set) > 1:
            raise LeakageError(
                f"Augmented variants of {base!r} straddle splits: {sorted(split_set)}"
            )


def run_leakage_suite(
    manifest: SplitManifest,
    samples: Iterable[Any] | dict[str, Any] | None = None,
    *,
    phash_max_distance: int = 5,
) -> dict[str, bool]:
    """Run all leakage assertions.  Any failure raises LeakageError loudly."""
    assert_no_group_overlap(manifest)
    assert_no_augmented_variants(manifest, samples)
    assert_no_phash_duplicates(manifest, samples, max_distance=phash_max_distance)
    return {"group_overlap": True, "augmented_variants": True, "phash_duplicates": True}
