"""Group bootstrap confidence intervals (resample GROUP ids, B = 2000)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np


@dataclass
class BootstrapResult:
    point: float
    low: float
    high: float
    samples: np.ndarray
    group_ids: list[str]
    group_counts: np.ndarray  # shape (B, n_groups)
    B: int
    alpha: float = 0.05
    extra: dict[str, Any] = field(default_factory=dict)


def _group_of(record: Any, group_key: Any) -> str:
    if callable(group_key):
        return str(group_key(record))
    if isinstance(record, dict):
        return str(record[group_key])
    return str(getattr(record, group_key))


def draw_group_counts(n_groups: int, B: int, seed: int = 0) -> np.ndarray:
    """Draw B bootstrap resamples of group multiplicities (each row sums to n_groups)."""
    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, n_groups, size=(int(B), n_groups))
    counts = np.zeros((int(B), n_groups), dtype=int)
    for b in range(int(B)):
        counts[b] = np.bincount(draws[b], minlength=n_groups)
    return counts


def group_bootstrap(
    records: Sequence[Any],
    metric_fn: Callable[[list[Any]], float],
    *,
    group_key: Any = "group_id",
    B: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> BootstrapResult:
    """Bootstrap over unique groups, never over images."""
    records = list(records)
    if not records:
        raise ValueError("No records")
    groups = sorted({_group_of(r, group_key) for r in records})
    n_groups = len(groups)
    if n_groups == 0:
        raise ValueError("No groups")
    by_group: dict[str, list[Any]] = {g: [] for g in groups}
    for r in records:
        by_group[_group_of(r, group_key)].append(r)

    point = float(metric_fn(list(records)))
    counts = draw_group_counts(n_groups, B, seed)
    samples = np.zeros(B, dtype=float)
    for b in range(B):
        expanded: list[Any] = []
        for gi, multiplicity in enumerate(counts[b]):
            if multiplicity:
                expanded.extend(by_group[groups[gi]] * int(multiplicity))
        samples[b] = float(metric_fn(expanded))
    low = float(np.percentile(samples, 100.0 * alpha / 2.0))
    high = float(np.percentile(samples, 100.0 * (1.0 - alpha / 2.0)))
    return BootstrapResult(
        point=point,
        low=low,
        high=high,
        samples=samples,
        group_ids=groups,
        group_counts=counts,
        B=int(B),
        alpha=float(alpha),
    )


def percentile_interval(
    samples: Sequence[float], *, alpha: float = 0.05
) -> tuple[float, float]:
    """2.5/97.5 percentiles by default (alpha=0.05)."""
    arr = np.asarray(samples, dtype=float)
    if arr.size == 0:
        raise ValueError("samples must be non-empty")
    low = float(np.percentile(arr, 100.0 * alpha / 2.0))
    high = float(np.percentile(arr, 100.0 * (1.0 - alpha / 2.0)))
    return low, high
