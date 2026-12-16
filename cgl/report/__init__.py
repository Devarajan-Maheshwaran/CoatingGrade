"""Reporting: tables, provenance ledger, two-track separation, summary."""
from .provenance_ledger import (
    ProvenanceLedger,
    ProvisionalNotAcknowledgedError,
    build_provenance_ledger,
    require_acknowledge_provisional,
)
from .recompute import (
    load_predictions_from_store,
    recompute_metrics_from_predictions,
    recompute_run_metrics,
)
from .summary import render_summary, write_report_artifacts
from .tables import (
    TrackSeparationError,
    assert_track_a_clean,
    assert_tracks_separate,
    build_report,
    track_b_table,
)
from .track_separation import (
    assert_no_shared_axes,
    assert_track_a_only,
    assert_track_b_only,
    load_vendor_context,
    plot_track_axes,
)

__all__ = [
    "build_report",
    "assert_tracks_separate",
    "assert_track_a_clean",
    "track_b_table",
    "TrackSeparationError",
    "assert_track_a_only",
    "assert_track_b_only",
    "assert_no_shared_axes",
    "plot_track_axes",
    "load_vendor_context",
    "build_provenance_ledger",
    "require_acknowledge_provisional",
    "ProvenanceLedger",
    "ProvisionalNotAcknowledgedError",
    "render_summary",
    "write_report_artifacts",
    "load_predictions_from_store",
    "recompute_metrics_from_predictions",
    "recompute_run_metrics",
]
