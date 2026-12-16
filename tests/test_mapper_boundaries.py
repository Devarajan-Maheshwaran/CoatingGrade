import math

import pytest

from cgl.grade.mapper import ProvisionalThresholdWarning, astm_d610, iso_ri


@pytest.mark.parametrize(
    "area,expected",
    [
        (0.0, 0),
        (0.05, 1),
        (0.0500001, 2),
        (0.5, 2),
        (0.5000001, 3),
        (1.0, 3),
        (1.000001, 4),
        (8.0, 4),
        (8.000001, 5),
        (35.0, 5),
        (100.0, 5),
    ],
)
def test_iso_ri_exact_boundaries_upper_inclusive(area, expected):
    with pytest.warns(ProvisionalThresholdWarning):
        res = iso_ri(area)
    assert res.grade == expected
    assert res.provenance.banding_convention == "upper_inclusive"


@pytest.mark.parametrize(
    "area,expected",
    [
        (0.0, 10),
        (0.01, 10),
        (0.0100001, 9),
        (0.03, 9),
        (0.0300001, 8),
        (0.10, 8),
        (0.1000001, 7),
        (0.30, 7),
        (0.3000001, 6),
        (1.00, 6),
        (1.0000001, 5),
        (3.00, 5),
        (3.0000001, 4),
        (10.00, 4),
        (10.000001, 3),
        (16.00, 3),
        (16.000001, 2),
        (33.00, 2),
        (33.000001, 1),
        (50.00, 1),
        (50.000001, 0),
        (100.0, 0),
    ],
)
def test_astm_d610_exact_boundaries(area, expected):
    with pytest.warns(ProvisionalThresholdWarning):
        res = astm_d610(area)
    assert res.grade == expected


def test_grade_bands():
    with pytest.warns(ProvisionalThresholdWarning):
        r1 = iso_ri(0.05)
        r4 = iso_ri(8.0)
        d1 = astm_d610(40.0)
        d0 = astm_d610(50.1)
    assert r1.band == (0.0, 0.05)
    assert r4.band == (1.0, 8.0)
    assert d1.grade == 1
    assert d1.band == (33.0, 50.0)
    assert d1.band == ">33-50"
    assert isinstance(d1.band, str)
    assert d1.band_string == ">33-50"
    assert d0.band == (50.0, None)
    assert d0.band == ">50"


@pytest.mark.parametrize(
    "area,band_string",
    [
        (0.005, "<=0.01"),
        (0.02, ">0.01-0.03"),
        (0.05, ">0.03-0.1"),
        (0.2, ">0.1-0.3"),
        (0.5, ">0.3-1.0"),
        (2.0, ">1.0-3.0"),
        (5.0, ">3-10"),
        (12.0, ">10-16"),
        (20.0, ">16-33"),
        (40.0, ">33-50"),
        (60.0, ">50"),
    ],
)
def test_astm_d610_band_strings(area, band_string):
    with pytest.warns(ProvisionalThresholdWarning):
        res = astm_d610(area)
    assert str(res.band) == band_string
    assert res.band == band_string
    grade, band, _dist = res
    assert grade == res.grade
    assert band == band_string


def test_iso_ri_rejects_bad_areas():
    with pytest.raises(ValueError):
        iso_ri(-0.1)
    with pytest.raises(ValueError):
        iso_ri(100.1)
    with pytest.raises(ValueError):
        iso_ri(float("nan"))


def test_midpoint_is_sensitivity_only():
    with pytest.warns(ProvisionalThresholdWarning):
        res = iso_ri(0.05, convention="midpoint")
    assert res.grade == 1.5
    assert res.provenance.banding_convention == "midpoint"
    with pytest.raises(ValueError):
        iso_ri(0.05, convention="whatever")


def test_boundary_flag_relative_20_percent():
    with pytest.warns(ProvisionalThresholdWarning):
        near = iso_ri(0.06)          # exactly +20 % of 0.05 -> flagged
        far = iso_ri(0.061)          # +22 % -> not flagged
        mid = iso_ri(0.3)            # near threshold 0.5? |0.3-0.5|/0.5=0.4 -> not flagged
        near35 = iso_ri(30.0)        # within 20 % of 35 -> flagged, high impact
    assert near.boundary_flagged is True
    assert far.boundary_flagged is False
    assert mid.boundary_flagged is False
    assert near35.boundary_flagged is True
    assert near35.high_impact_unverified is True


def test_astm_boundary_flag_and_size_histogram():
    import numpy as np

    with pytest.warns(ProvisionalThresholdWarning):
        near = astm_d610(0.011)  # within 20 % of 0.01? |0.011-0.01|/0.01 = 0.1 -> flagged
        far = astm_d610(0.02)    # |0.02-0.01|/0.01 = 1.0, |0.02-0.03|/0.03=0.33 -> not flagged
        through = astm_d610(1.0)
    assert near.boundary_flagged is True
    assert far.boundary_flagged is False
    assert through.boundary_flagged is True  # exactly on threshold
    mask = np.zeros((20, 20), dtype=bool)
    mask[1:3, 1:3] = True
    mask[10:14, 10:14] = True
    with pytest.warns(ProvisionalThresholdWarning):
        res = astm_d610(1.0, mask=mask)
    stats = res.distribution_stats
    assert stats["component_count"] == 2
    assert "size_histogram" in stats
    assert sum(stats["size_histogram"].values()) == stats["component_count"]
    assert "spatial_clustering" in stats
    assert res.boundary_flagged is True
