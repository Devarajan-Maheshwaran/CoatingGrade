"""Minimal Streamlit dashboard stub for CoatingGrade Lab.

Provenance banner + track labels are present even in the stub (FR-DB-10).
"""
from __future__ import annotations

import warnings

from cgl.grade import thresholds as T
from cgl.grade.mapper import iso_ri, area_pct
from cgl.report.tables import TRACK_A_LABEL, TRACK_B_DISCLAIMER

PROVENANCE_BANNER = (
    f"STANDARDS: {T.ISO_RI_STANDARD} edition={T.ISO_RI_EDITION} "
    f"(Table 1 / §5.2). "
    + ("WARNING: PROVISIONAL values — verify against the purchased standard. " if T.PROVISIONAL else "")
    + f"High-impact unverified: Ri5 upper anchor = {T.HIGH_IMPACT_UNVERIFIED['iso_ri_5_upper_pct']}%."
)


def demo_grade(area_percent: float) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = iso_ri(area_percent)
    return {
        "grade": res.grade,
        "label": f"Ri {res.grade}",
        "interval_label": f"Ri {res.grade} [Ri {res.grade}, Ri {res.grade}]",
        "provenance_warning": res.provenance.warning_text,
        "boundary_flagged": res.boundary_flagged,
    }


def main() -> None:
    try:
        import streamlit as st  # type: ignore
    except Exception:
        print(PROVENANCE_BANNER)
        print(TRACK_A_LABEL)
        print(TRACK_B_DISCLAIMER if False else "Track B (vendor claims) is separate and never plotted.")
        return

    st.set_page_config(page_title="CoatingGrade Lab", layout="wide")
    st.title("CoatingGrade Lab — minimal dashboard")
    st.error(PROVENANCE_BANNER)
    st.caption(TRACK_A_LABEL)
    st.subheader("Frame")
    uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
    area = st.slider("Measured defect area % of explicit ROI", 0.0, 50.0, 0.5, 0.01)
    result = demo_grade(area)
    st.metric("Grade", result["label"])
    st.write("Interval (placeholder until model inference is wired):", result["interval_label"])
    if result["boundary_flagged"]:
        st.warning("Boundary-adjacent sample: area is within ±20 % of a threshold.")
    if uploaded is not None:
        st.info("Uploaded frame received. Model inference and quality gate are not wired in this phase.")
    with st.expander("Track B — Vendor context (collapsed, not comparable)"):
        st.warning(TRACK_B_DISCLAIMER)
        st.write("Static context table only. reproduced: false. Never plotted or ranked.")


if __name__ == "__main__":
    main()
