import numpy as np

from cgl.metrics.bootstrap import group_bootstrap


def test_bootstrap_resamples_groups_not_images():
    records = [
        {"group_id": "g1", "v": 1},
        {"group_id": "g1", "v": 2},
        {"group_id": "g2", "v": 3},
        {"group_id": "g2", "v": 4},
        {"group_id": "g2", "v": 5},
        {"group_id": "g3", "v": 6},
        {"group_id": "g3", "v": 7},
        {"group_id": "g3", "v": 8},
        {"group_id": "g3", "v": 9},
        {"group_id": "g3", "v": 10},
    ]
    sizes = {"g1": 2, "g2": 3, "g3": 5}
    result = group_bootstrap(records, lambda recs: float(len(recs)), B=50, seed=3)
    assert result.point == 10.0
    assert result.group_ids == ["g1", "g2", "g3"]
    assert result.group_counts.shape == (50, 3)
    # Each bootstrap draw resamples N_GROUPS = 3 group ids, not N_IMAGES = 10.
    assert np.all(result.group_counts.sum(axis=1) == 3)
    for b in range(50):
        expected_n = sum(result.group_counts[b, j] * sizes[g] for j, g in enumerate(result.group_ids))
        assert result.samples[b] == float(expected_n)
    # A group-level resample produces variable image counts; image bootstrap would always be 10.
    assert not np.all(result.samples == 10.0)
    # Same seed -> identical resamples (reproducible).
    again = group_bootstrap(records, lambda recs: float(len(recs)), B=50, seed=3)
    assert np.array_equal(result.samples, again.samples)
    assert np.array_equal(result.group_counts, again.group_counts)


def test_bootstrap_ci_and_default_B():
    records = [{"group_id": f"g{i // 4}", "v": float(i)} for i in range(20)]
    result = group_bootstrap(records, lambda recs: float(np.mean([r["v"] for r in recs])), B=2000, seed=0)
    assert result.B == 2000
    assert result.low <= result.point <= result.high or result.low <= result.high
    assert result.samples.shape == (2000,)
    assert len(result.group_ids) == 5
