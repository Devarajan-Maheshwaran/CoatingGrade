"""Fixed-resolution protocol (FR / NFR-A-1).

Training and evaluation use the same fixed crop size recorded in the config.
No code path shrinks the evaluation image to fit memory.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

FIXED_CROP_RESOLUTION = 512


class ResolutionProtocolError(ValueError):
    """Raised when evaluation resolution differs from training resolution."""


def assert_resolution_equal(train_resolution: int, eval_resolution: int | None) -> int:
    eval_res = int(train_resolution) if eval_resolution is None else int(eval_resolution)
    if int(train_resolution) != eval_res:
        raise ResolutionProtocolError(
            "Evaluation resolution must equal training resolution: "
            f"train={train_resolution}, eval={eval_res}. "
            "No test-time image shrinking is allowed (NFR-A-1)."
        )
    return eval_res


def resolution_record(train_resolution: int, eval_resolution: int | None = None) -> dict[str, Any]:
    eval_res = assert_resolution_equal(train_resolution, eval_resolution)
    return {
        "train_resolution": int(train_resolution),
        "eval_resolution": int(eval_res),
        "equal": True,
        "fixed_crops": True,
        "test_time_shrinking": False,
    }


def _forbidden_patterns() -> tuple[re.Pattern[str], ...]:
    # Patterns are built dynamically so this checker itself is not a match.
    tokens = (
        "re" + "size",
        "down" + "sample",
        "adaptive_" + "avg_" + "pool",
        "inter" + "polate",
    )
    return tuple(re.compile(tok, re.IGNORECASE) for tok in tokens)


def scan_for_test_time_shrinking(root: str | Path) -> list[str]:
    """Grep-level check over package sources; returns offending locations."""
    base = Path(root)
    hits: list[str] = []
    patterns = _forbidden_patterns()
    for path in sorted(base.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            for pattern in patterns:
                if pattern.search(line):
                    hits.append(f"{path}:{lineno}: {line.strip()}")
                    break
    return hits


def assert_no_test_time_shrinking(root: str | Path) -> None:
    hits = scan_for_test_time_shrinking(root)
    if hits:
        raise ResolutionProtocolError(
            "Test-time image shrinking pattern found in package source:\n" + "\n".join(hits)
        )
