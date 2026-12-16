import pytest

from cgl.data.registry import get_dataset
from cgl.grade.mapper import (
    PooledGradeSpaceError,
    assert_rusting_only,
    pool_grade_spaces,
)


@pytest.mark.parametrize(
    "parts",
    [
        ("rusting", "blistering"),
        ("rusting", "cracking"),
        ("rusting", "flaking"),
        ("ISO 4628-3", "ISO 4628-5"),
        ("rusting", "ISO 4628-2"),
    ],
)
def test_pooling_iso_parts_raises(parts):
    with pytest.raises(PooledGradeSpaceError):
        pool_grade_spaces(*parts)
    with pytest.raises(PooledGradeSpaceError):
        assert_rusting_only(list(parts))


def test_non_rusting_alone_cannot_enter_pooled_ordinal_space():
    with pytest.raises(PooledGradeSpaceError):
        pool_grade_spaces("flaking")
    with pytest.raises(PooledGradeSpaceError):
        assert_rusting_only(["blistering"])
    with pytest.raises(PooledGradeSpaceError):
        assert_rusting_only("unknown_part")


def test_rusting_only_is_allowed():
    assert pool_grade_spaces("rusting") == "rusting"
    assert pool_grade_spaces("ISO 4628-3") == "rusting"
    assert assert_rusting_only(["rusting"]) == "rusting"


def test_vt_label_standard_is_not_iso():
    vt = get_dataset("vt")
    assert "AASHTO" in vt.label_standard
    assert "ISO 4628" not in vt.label_standard
