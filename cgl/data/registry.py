"""Dataset registry: metadata, checksums, licence, label standard."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .sample import Sample  # noqa: F401  (re-export convenience)

VT_LABEL_STANDARD = "AASHTO/BIRM"


class ChecksumError(ValueError):
    """Downloaded/cached file does not match the expected checksum."""


class QualitativeOnlyError(RuntimeError):
    """Dataset is qualitative-only and cannot enter a metric table."""


class RegistryError(ValueError):
    """Registry metadata violates a hard rule (for example VT labelled as ISO)."""


@dataclass(frozen=True)
class DatasetEntry:
    id: str
    name: str
    source_url: str
    download_url: str
    doi: str | None
    licence: str
    image_count: int
    annotation_type: str
    label_space: str
    label_standard: str
    known_leakage_risk: str
    sha256: str | None = None
    checksum_algorithm: str = "sha256"
    qualitative_only: bool = False
    allow_augmented_default: bool = False
    notes: str = ""
    download_instructions: str = ""
    references: tuple[dict[str, str], ...] = ()
    published_split: str | None = None
    split_correction: str | None = None
    datasheet_reserved: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.id == "vt":
            # Hard registry rule: VT states are AASHTO/BIRM, never ISO 4628.
            if self.label_standard != VT_LABEL_STANDARD:
                raise RegistryError(
                    "VT label_standard must be exactly 'AASHTO/BIRM' (not ISO 4628). "
                    f"Got {self.label_standard!r}."
                )
            if "ISO" in self.label_standard.upper():
                raise RegistryError("VT label_standard must not claim ISO 4628 labels.")
        if self.id == "mavecodd" and not self.qualitative_only:
            raise RegistryError("MaVeCoDD must be registered with qualitative_only=True.")
        if self.sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise RegistryError(
                f"sha256 for {self.id!r} must be 64 lowercase hex characters, got {self.sha256!r}"
            )
        if self.datasheet_reserved is None:
            object.__setattr__(
                self,
                "datasheet_reserved",
                {
                    "croissant:name": self.name,
                    "croissant:identifier": self.doi or self.id,
                    "croissant:license": self.licence,
                    "croissant:url": self.download_url,
                    "croissant:sha256": self.sha256,
                    "croissant:description": self.annotation_type,
                    "croissant:label_standard": self.label_standard,
                },
            )

    @property
    def checksum(self) -> str | None:
        """Backwards-compatible alias for the sha256 field."""
        return self.sha256

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["checksum"] = self.sha256
        return data


REGISTRY: dict[str, DatasetEntry] = {
    "vt": DatasetEntry(
        id="vt",
        name="VT Corrosion CS (Corrosion Condition State Semantic Segmentation Dataset)",
        source_url="https://doi.org/10.7294/16624663",
        download_url=(
            "https://data.lib.vt.edu/articles/dataset/"
            "Corrosion_Condition_State_Semantic_Segmentation_Dataset/16624663"
        ),
        doi="10.7294/16624663",
        licence="CC0 1.0 Universal (verified via DataCite)",
        image_count=440,
        annotation_type="pixel masks + 4-class condition state (good/fair/poor/severe)",
        label_space="4-level ordinal: good / fair / poor / severe",
        label_standard=VT_LABEL_STANDARD,
        known_leakage_risk=(
            "Published split 396/44 is random; near-duplicate patches of the same bridge "
            "detail can straddle train/test. Re-split by source report/detail."
        ),
        sha256=None,
        notes=(
            "Primary ordinal-CRC testbed in its own 4-level AASHTO/BIRM space; "
            "cannot validate ISO 4628-3 Ri. Sha256 is computed when downloaded and "
            "passed to `cgl data register vt --file`."
        ),
        download_instructions=(
            "Download the VT Corrosion CS dataset archive from the download URL into "
            "data/vt (or set data_root in the config), then run `cgl data register vt "
            "--file <archive>` to record its sha256."
        ),
        references=(
            {
                "citation": "Corrosion Condition State Semantic Segmentation Dataset, "
                "University Libraries, Virginia Tech (2021)",
                "doi": "10.7294/16624663",
                "url": "https://doi.org/10.7294/16624663",
            },
        ),
        published_split="396 train / 44 test (random)",
        split_correction=(
            "Published 396/44 split is random and leaks near-duplicates. "
            "Re-split by source structural detail (source report/detail)."
        ),
    ),
    "zhoushan": DatasetEntry(
        id="zhoushan",
        name="Zhoushan seawater station coating panels",
        source_url="https://www.mdpi.com/2077-1312/13/10/1842",
        download_url="https://www.mdpi.com/2077-1312/13/10/1842",
        doi="10.3390/jmse13101842",
        licence="See MDPI article terms; request data via the article data availability statement",
        image_count=125,
        annotation_type=(
            "pixel masks (severe corrosion dominated); ~125 originals, 1,266 with augmentation"
        ),
        label_space="corrosion masks; area-derived grade (provisional)",
        label_standard="ISO 4628-3:2024 area-derived, provisional (not shipped by dataset)",
        known_leakage_risk=(
            "1,266 augmented images derived from ~125 originals (2025 paper: 8 coating systems, "
            "24/60/96 months). Augmented variants must never straddle splits."
        ),
        sha256=None,
        allow_augmented_default=False,
        notes=(
            "Loader defaults to unaugmented images only. The 2024 paper (JMSE 12(7):1090) "
            "reported 104 originals / 1,246 augmented; the 2025 paper (JMSE 13(10):1842) "
            "revises this to 125 originals / 1,266 augmented. sha256 is computed on download."
        ),
        download_instructions=(
            "Obtain the Zhoushan seawater station images from the authors/MDPI article as "
            "described in the data availability statement and place only the original "
            "(unaugmented) images under data/zhoushan."
        ),
        references=(
            {
                "citation": "JMSE 2024, 12(7), 1090",
                "doi": "10.3390/jmse12071090",
                "url": "https://www.mdpi.com/2077-1312/12/7/1090",
            },
            {
                "citation": "JMSE 2025, 13(10), 1842",
                "doi": "10.3390/jmse13101842",
                "url": "https://www.mdpi.com/2077-1312/13/10/1842",
            },
        ),
    ),
    "icd4": DatasetEntry(
        id="icd4",
        name="ICD-4 coating line defect segmentation",
        source_url="https://www.sciencedirect.com/science/article/abs/pii/S0263224126015885",
        download_url="https://www.sciencedirect.com/science/article/abs/pii/S0263224126015885",
        doi=None,
        licence="See Measurement (Elsevier) article terms",
        image_count=3099,
        annotation_type=(
            "3,099 segmentation instances, 4 defect types "
            "(electric arc damage / unplated / crack / wrinkle)"
        ),
        label_space="4 coating-line defect classes (arc damage / unplated / crack / wrinkle)",
        label_standard="ICD-4 segmentation labels (NOT ISO 4628)",
        known_leakage_risk="Instance-level near-duplicates may exist along a coating line.",
        sha256=None,
        notes=(
            "Coating-defect segmentation proxy only; no graded severity labels. "
            "Image count is the paper's 3,099 segmentation instances. sha256 is computed on download."
        ),
        download_instructions=(
            "Request or download ICD-4 from the Measurement (Elsevier) article/repository "
            "and extract under data/icd4."
        ),
        references=(
            {
                "citation": "FreqDETR, Measurement 280 (2026)",
                "doi": "",
                "url": "https://www.sciencedirect.com/science/article/abs/pii/S0263224126015885",
            },
        ),
    ),
    "mavecodd": DatasetEntry(
        id="mavecodd",
        name="MaVeCoDD marine vessel corrosion ROI dataset",
        source_url="https://data.mendeley.com/datasets/ry392rp8cj/1",
        download_url="https://data.mendeley.com/datasets/ry392rp8cj/1",
        doi="10.17632/ry392rp8cj.1",
        licence="CC BY 4.0 (verified via DataCite, 2021)",
        image_count=167,
        annotation_type="inspector ROI rectangles (approx. 91 labelled + 76 raw images)",
        label_space="fuzzy positive ROI: corroded and/or could produce rust",
        label_standard="none (no grades, no severity, no pixel masks)",
        known_leakage_risk=(
            "2 sites x 1 vessel each (~91 labelled + 76 raw); camera, resolution, vessel, "
            "site and lighting are confounded. Cannot be split by vessel."
        ),
        sha256=None,
        qualitative_only=True,
        notes=(
            "Qualitative / zero-shot hull case study only. Must never enter a metric table. "
            "sha256 is computed when the archive is downloaded."
        ),
        download_instructions=(
            "Download the MaVeCoDD archive from the Mendeley Data URL into data/mavecodd "
            "and run `cgl data register mavecodd --file <archive>` to record its sha256."
        ),
        references=(
            {
                "citation": "MaVeCoDD Dataset: Marine Vessel Hull Corrosion in Dry-Dock Images",
                "doi": "10.17632/ry392rp8cj.1",
                "url": "https://data.mendeley.com/datasets/ry392rp8cj/1",
            },
        ),
    ),
}


def validate_registry(registry: dict[str, DatasetEntry] | None = None) -> None:
    """Validate every record.  Raises RegistryError on missing or invalid fields."""
    reg = REGISTRY if registry is None else registry
    for key, entry in reg.items():
        if key != entry.id:
            raise RegistryError(f"Registry key {key!r} does not match entry id {entry.id!r}")
        for field_name in (
            "licence",
            "annotation_type",
            "label_standard",
            "known_leakage_risk",
            "download_url",
            "source_url",
        ):
            value = getattr(entry, field_name)
            if not isinstance(value, str) or not value.strip():
                raise RegistryError(f"Dataset {entry.id!r} has empty {field_name}")
        if not isinstance(entry.image_count, int) or entry.image_count <= 0:
            raise RegistryError(f"Dataset {entry.id!r} must record a positive image_count")
        if entry.sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", entry.sha256):
            raise RegistryError(f"Dataset {entry.id!r} sha256 must be 64 lowercase hex chars")
        if entry.id == "vt":
            if entry.label_standard != VT_LABEL_STANDARD:
                raise RegistryError("VT registry entry must have label_standard='AASHTO/BIRM'")
            if "ISO" in entry.label_standard.upper():
                raise RegistryError("VT registry entry must not use ISO labels")
        if entry.id == "mavecodd" and not entry.qualitative_only:
            raise RegistryError("MaVeCoDD registry entry must have qualitative_only=True")


validate_registry()


def get_dataset(dataset_id: str) -> DatasetEntry:
    key = dataset_id.lower()
    if key not in REGISTRY:
        raise KeyError(f"Unknown dataset: {dataset_id!r}. Known: {sorted(REGISTRY)}")
    return REGISTRY[key]


def list_datasets() -> list[DatasetEntry]:
    return list(REGISTRY.values())


def assert_metric_eligible(dataset_id: str) -> None:
    entry = get_dataset(dataset_id)
    if entry.qualitative_only:
        raise QualitativeOnlyError(
            f"Dataset {entry.id!r} is qualitative_only=True and cannot enter a metric table."
        )


def assert_metric_table_dataset(dataset_id: str | None) -> None:
    """Guard for metric table builders: qualitative-only datasets always raise."""
    if not dataset_id:
        return
    key = str(dataset_id).lower()
    if key in REGISTRY:
        entry = REGISTRY[key]
        if entry.qualitative_only:
            raise QualitativeOnlyError(
                f"Dataset {entry.id!r} is qualitative_only=True and cannot enter a metric table."
            )


def default_data_root(dataset_id: str) -> Path:
    return Path("data") / get_dataset(dataset_id).id


def compute_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksum(path: str | Path, expected: str | None) -> str:
    actual = compute_sha256(path)
    if expected is not None and actual != expected:
        raise ChecksumError(f"Checksum mismatch for {path}: expected {expected}, got {actual}")
    return actual


def write_registry_entry(dataset_id: str, out_path: str | Path, file_path: str | Path | None = None) -> Path:
    """Write a registry entry JSON (used by `cgl data register <name>`)."""
    entry = get_dataset(dataset_id)
    data = entry.to_dict()
    if file_path is not None:
        data["verified_checksum"] = verify_checksum(file_path, entry.sha256)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    return out


def datasheet_markdown(dataset_id: str) -> str:
    """Generate a datasheet.md from registry fields (Croissant fields reserved)."""
    e = get_dataset(dataset_id)
    reserved = json.dumps(e.datasheet_reserved or {}, indent=2, sort_keys=True)
    refs = "\n".join(
        f"- {r.get('citation', '')} — doi: {r.get('doi') or 'n/a'} — {r.get('url', '')}"
        for r in (e.references or ())
    ) or "- (none recorded)"
    lines = [
        f"# Datasheet — {e.name}",
        "",
        "<!-- GENERATED from cgl.data.registry — do not edit by hand. -->",
        "",
        "## Identity",
        "",
        f"- id: `{e.id}`",
        f"- name: {e.name}",
        f"- source_url: {e.source_url}",
        f"- download_url: {e.download_url}",
        f"- doi: {e.doi}",
        f"- licence: {e.licence}",
        f"- image_count: {e.image_count}",
        "",
        "## Annotation and labels",
        "",
        f"- annotation_type: {e.annotation_type}",
        f"- label_space: {e.label_space}",
        f"- label_standard: {e.label_standard}",
        f"- qualitative_only: {e.qualitative_only}",
        f"- allow_augmented_default: {e.allow_augmented_default}",
        "",
        "## Leakage and splits",
        "",
        f"- known_leakage_risk: {e.known_leakage_risk}",
        f"- published_split: {e.published_split}",
        f"- split_correction: {e.split_correction}",
        "",
        "## Integrity",
        "",
        f"- checksum_algorithm: {e.checksum_algorithm}",
        f"- sha256: {e.sha256}",
        "- sha256 status: "
        + ("recorded" if e.sha256 else "not published by source; compute on download with `cgl data register`"),
        "",
        "## Download instructions",
        "",
        e.download_instructions or e.notes,
        "",
        "## References",
        "",
        refs,
        "",
        "## Notes",
        "",
        e.notes,
        "",
        "## Croissant-compatible fields (reserved)",
        "",
        "```json",
        reserved,
        "```",
    ]
    return "\n".join(lines) + "\n"


def write_datasheet(dataset_id: str, out_path: str | Path | None = None) -> Path:
    e = get_dataset(dataset_id)
    out = Path(out_path) if out_path is not None else Path("datasheets") / e.id / "datasheet.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(datasheet_markdown(e.id), encoding="utf-8")
    return out
