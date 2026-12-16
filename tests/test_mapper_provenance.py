import numpy as np
import pytest

from cgl.grade import thresholds as T
from cgl.grade.mapper import (
    ProvisionalThresholdWarning,
    area_pct,
    astm_d610,
    iso_r_pct,
    iso_ri,
)


def test_every_mapper_returns_full_provenance_and_provisional_warning():
    with pytest.warns(ProvisionalThresholdWarning):
        ri = iso_ri(0.6)
    with pytest.warns(ProvisionalThresholdWarning):
        rp = iso_r_pct(0.6)
    with pytest.warns(ProvisionalThresholdWarning):
        d = astm_d610(0.6)

    for prov in (ri.provenance, rp.provenance, d.provenance):
        assert prov.standard
        assert prov.edition == "provisional"
        assert prov.table
        assert prov.method
        assert len(prov.values_hash) == 64
        assert prov.provisional is True
        assert "PROVISIONAL" in prov.warning_text
        payload = prov.to_dict()
        for key in ("standard", "edition", "table", "method", "values_hash"):
            assert key in payload


def test_values_hash_changes_with_table_and_is_stable():
    h1 = T.values_hash_iso_ri()
    h2 = T.values_hash_iso_ri()
    assert h1 == h2
    assert h1 != T.values_hash_astm_d610()
    assert h1 != T.values_hash_iso_r_pct()


def test_provisional_flag_and_high_impact():
    assert T.PROVISIONAL is True
    assert T.HIGH_IMPACT_UNVERIFIED["iso_ri_5_upper_pct"] == 35.0
    with pytest.warns(ProvisionalThresholdWarning):
        res = iso_ri(1.0)
    assert "iso_ri_5_upper_pct=35.0" in res.provenance.high_impact_unverified


def test_iso_r_pct_returns_measured_percent_no_invented_category():
    with pytest.warns(ProvisionalThresholdWarning):
        res = iso_r_pct(0.7)
    assert res.percent == pytest.approx(0.7)
    assert res.category is None
    assert res.provenance.method.startswith("Method 2")
    with pytest.raises(NotImplementedError, match="§5.2"):
        res.lookup_category()


def test_area_pct_requires_explicit_roi():
    mask = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    roi = np.ones((2, 2), dtype=np.uint8)
    assert area_pct(mask, roi) == pytest.approx(50.0)
    small_roi = np.array([[1, 1], [1, 0]], dtype=np.uint8)
    assert area_pct(mask, small_roi) == pytest.approx(100.0 * 2 / 3)
    with pytest.raises(ValueError):
        area_pct(mask, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        area_pct(mask, np.zeros((2, 2), dtype=bool))
    with pytest.raises(ValueError):
        area_pct(mask, np.zeros((3, 3), dtype=bool))


def test_astm_distribution_unknown_without_mask_and_stats_with_mask():
    with pytest.warns(ProvisionalThresholdWarning):
        no_mask = astm_d610(0.4)
    assert no_mask.distribution_type == "UNKNOWN"
    assert no_mask.exploratory_distribution is True
    mask = np.zeros((20, 20), dtype=bool)
    mask[2:4, 2:4] = True
    mask[12:14, 12:14] = True
    with pytest.warns(ProvisionalThresholdWarning):
        with_mask = astm_d610(0.4, mask=mask)
    stats = with_mask.distribution_stats
    assert stats["component_count"] == 2
    assert with_mask.distribution_type in {"S", "G", "P", "H", "UNKNOWN"}
    # distribution type is not ordinal and must not enter the CRC loss
    grade, band, dist = with_mask
    assert isinstance(grade, int)
    assert dist == with_mask.distribution_type
