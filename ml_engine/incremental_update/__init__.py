"""Verified incremental graph updating, validation gate, and k-hop GNN recomputation."""

from ml_engine.incremental_update.exceptions import (
    IncrementalDataNotReadyError,
    IncrementalUpdateError,
)
from ml_engine.incremental_update.pipeline import (
    Phase9Config,
    get_updates_status,
    load_phase9_config,
    load_updates_report,
    reset_update_workspace,
    run_phase9_benchmark_pipeline,
    submit_and_verify_updates,
)
from ml_engine.incremental_update.updater import (
    ARCHITECTURAL_LIMITATION_NOTE,
    apply_verified_edges_to_state,
    benchmark_graph_sizes_and_volumes,
    run_incremental_vs_full_recomputation,
)
from ml_engine.incremental_update.verifier import (
    CandidateEdgeRecord,
    VerificationOutcome,
    verify_incoming_records,
)

__all__ = [
    "ARCHITECTURAL_LIMITATION_NOTE",
    "CandidateEdgeRecord",
    "IncrementalDataNotReadyError",
    "IncrementalUpdateError",
    "Phase9Config",
    "VerificationOutcome",
    "apply_verified_edges_to_state",
    "benchmark_graph_sizes_and_volumes",
    "get_updates_status",
    "load_phase9_config",
    "load_updates_report",
    "reset_update_workspace",
    "run_incremental_vs_full_recomputation",
    "run_phase9_benchmark_pipeline",
    "submit_and_verify_updates",
    "verify_incoming_records",
]
