"""Single source of truth for standards-derived thresholds.

ALL VALUES IN THIS MODULE ARE PROVISIONAL (``PROVISIONAL = True``) until the
purchased ISO 4628-3:2024 standard has been read.  ISO 4628-3:2016 values
(0.05 / 0.5 / 1 / 8 / 40-50 %) are superseded; the 2024 edition corrected the
Ri 5 figure in Figure A.5 (reported as ~35 % in secondary sources) and added
Method 2 (R%).  ASTM D610 bands come from public excerpts and are still marked
provisional until the purchased edition is checked.

No other module may hard-code a threshold.  Every mapper call must record a
Provenance object that includes the hash of the values used (see
``cgl.grade.mapper``).
"""
from __future__ import annotations

import hashlib
import json

PROVISIONAL = True

ISO_RI_EDITION = "provisional"
ISO_RI_STANDARD = "ISO 4628-3"
ISO_RI_TABLE = "Table 1"

# Upper-inclusive bands (area_pct == bound belongs to the lower-severity grade).
# Ri 0: area == 0; Ri 1: <= 0.05; Ri 2: <= 0.5; Ri 3: <= 1.0; Ri 4: <= 8.0;
# Ri 5: > 8.0 (upper anchor 35 %, clamped: > 35 stays Ri 5).
ISO_RI_UPPER_BOUNDS = {
    0: 0.0,
    1: 0.05,
    2: 0.5,
    3: 1.0,
    4: 8.0,
    5: 35.0,
}

# The Ri 5 upper anchor is the single highest-impact provisional value.
HIGH_IMPACT_UNVERIFIED = {
    "iso_ri_5_upper_pct": 35.0,
    "note": (
        "2016 edition gave 40-50 %; ISO 4628-3:2024 corrected Figure A.5. "
        "This value shifts the upper end of Ri 5 and boundary-adjacent analysis. "
        "Verify against purchased Table 1 before reporting final numbers."
    ),
}

ISO_RI_THRESHOLD_PCTS = (0.05, 0.5, 1.0, 8.0, 35.0)

# ASTM D610-08(2019) rust grades 10..0, upper-inclusive upper bounds.
# Grade 10: <= 0.01; 9: <= 0.03; ...; 1: >33 to <=50; 0: >50.
ASTM_D610_STANDARD = "ASTM D610"
ASTM_D610_EDITION = "provisional"
ASTM_D610_TABLE = "Table 1"
ASTM_D610_UPPER_BOUNDS = {
    10: 0.01,
    9: 0.03,
    8: 0.10,
    7: 0.30,
    6: 1.00,
    5: 3.00,
    4: 10.00,
    3: 16.00,
    2: 33.00,
    1: 50.00,
    0: 100.00,  # sentinel: grade 0 is area > 50 (no upper bound)
}

ASTM_D610_THRESHOLD_PCTS = (0.01, 0.03, 0.10, 0.30, 1.00, 3.00, 10.00, 16.00, 33.00, 50.00)

# ISO 4628-3:2024 Method 2 (R%) is a measured percentage.  No R0-R5 category
# lookup is implemented: the §5.2 category semantics have not been verified.
ISO_R_PCT_TABLE = "§5.2"
ISO_R_PCT_THRESHOLD_PCTS = (0.05, 0.5, 1.0, 8.0, 35.0)


def _values_hash(payload: object) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def values_hash_iso_ri() -> str:
    return _values_hash(
        {
            "standard": ISO_RI_STANDARD,
            "edition": ISO_RI_EDITION,
            "table": ISO_RI_TABLE,
            "method": "Method 1",
            "upper_bounds": {str(k): v for k, v in ISO_RI_UPPER_BOUNDS.items()},
            "convention": "upper_inclusive",
        }
    )


def values_hash_iso_r_pct() -> str:
    return _values_hash(
        {
            "standard": ISO_RI_STANDARD,
            "edition": ISO_RI_EDITION,
            "table": ISO_R_PCT_TABLE,
            "method": "Method 2",
            "thresholds": list(ISO_R_PCT_THRESHOLD_PCTS),
        }
    )


def values_hash_astm_d610() -> str:
    return _values_hash(
        {
            "standard": ASTM_D610_STANDARD,
            "edition": ASTM_D610_EDITION,
            "table": ASTM_D610_TABLE,
            "method": "§5.3/§5.5 area-percent",
            "upper_bounds": {str(k): v for k, v in ASTM_D610_UPPER_BOUNDS.items()},
            "convention": "upper_inclusive",
        }
    )


# Nominal standard editions for doctor / provenance displays.
STANDARDS_EDITION = {
    "iso_4628_3": ISO_RI_EDITION,
    "iso_4628_3_expected": "ISO 4628-3:2024",
    "iso_4628_2": "not loaded",
    "iso_4628_4": "not loaded",
    "iso_4628_5": "not loaded",
    "astm_d610": "provisional",
    "iso_13076": "not loaded",
}
