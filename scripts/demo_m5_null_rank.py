"""Seeded null experiment for RQ1: identical-quality models must give rho near zero."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cgl.metrics.rank import seeded_null_experiment  # noqa: E402


def main() -> int:
    result = seeded_null_experiment(12, seed=0, B=2000)
    print(
        json.dumps(
            {
                "experiment": "seeded_null_identical_quality",
                "n_models": result["n_models"],
                "spearman": result["spearman"],
                "kendall": result["kendall"],
                "spearman_ci": {
                    "low": result["spearman_ci"]["low"],
                    "high": result["spearman_ci"]["high"],
                    "B": result["spearman_ci"]["B"],
                },
                "leave_one_model_out_rows": len(result["leave_one_model_out"]),
                "note": result["note"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
