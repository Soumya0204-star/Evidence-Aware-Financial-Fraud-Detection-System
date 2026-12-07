"""Pydantic schemas for Phase 9 verified incremental graph updating APIs."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class GraphUpdateStatusResponse(BaseModel):
    inputs_ready: bool
    updates_ready: bool
    generated_at: str | None = None
    model_key: str | None = None
    active_observed_edges: int
    architectural_note: str
    artifacts: dict[str, str | None]


class GraphUpdateBenchmarkRequest(BaseModel):
    model_key: Literal["gat", "graphsage"] = "gat"


class GraphUpdateBenchmarkResponse(BaseModel):
    status: str
    message: str
    report: dict[str, Any]


class GraphUpdateJobStatusResponse(BaseModel):
    job_id: str
    status: Literal["pending", "running", "completed", "failed"]
    progress_pct: int
    message: str
    started_at: str
    completed_at: str | None = None
    error: str | None = None


class GraphUpdateReportResponse(BaseModel):
    available: bool
    report: dict[str, Any] | None = None


class CandidateEdgeSubmissionItem(BaseModel):
    src_tx_id: int
    dst_tx_id: int
    timestep: int
    source: str = "simulated_manual_submission"
    verification_state: str = "verified"
    reason: str = "Simulated user-submitted relationship evidence"
    is_simulated: bool = True


class GraphUpdateSubmitRequest(BaseModel):
    records: list[CandidateEdgeSubmissionItem] | None = None
    sample_valid_count: int = Field(default=10, ge=1, le=200)
    include_invalid_demo: bool = True
    verify_full_equivalence: bool = True
    model_key: Literal["gat", "graphsage"] = "gat"


class VerificationOutcomeItem(BaseModel):
    edge_id: str
    src_tx_id: int
    dst_tx_id: int
    timestep: int
    source: str
    verification_state: str | None = None
    accepted: bool
    status: str
    reason: str
    is_simulated: bool | None = True


class AffectedTxChangeItem(BaseModel):
    tx_id: int
    prob_before: float
    prob_after: float
    abs_change: float
    flipped_decision: bool


class RecomputationStatsSchema(BaseModel):
    affected_nodes_count: int
    recomputed_nodes_count: int
    full_graph_nodes: int
    recompute_fraction: float
    incremental_latency_ms: float
    full_latency_ms: float
    speedup_ratio: float
    incremental_peak_tracemalloc_mb: float
    full_peak_tracemalloc_mb: float
    process_rss_mb: float
    max_abs_prob_change: float
    mean_abs_prob_change_affected: float
    decision_flips_count: int
    max_abs_diff_vs_full: float
    affected_sample: list[AffectedTxChangeItem]


class GraphUpdateSubmitResponse(BaseModel):
    update_id: str
    total_submitted: int
    accepted_count: int
    rejected_count: int
    edges_before: int
    edges_after: int
    outcomes: list[VerificationOutcomeItem]
    recomputation: RecomputationStatsSchema


class GraphUpdateRunSummary(BaseModel):
    update_id: str
    created_at: str
    total_submitted: int
    accepted_count: int
    rejected_count: int
    edges_before: int
    edges_after: int
    affected_nodes_count: int
    recomputed_nodes_count: int
    incremental_latency_ms: float
    full_latency_ms: float
    speedup_ratio: float
    max_abs_diff_vs_full: float
    decision_flips_count: int


class GraphUpdateHistoryResponse(BaseModel):
    runs: list[GraphUpdateRunSummary]
    recent_outcomes: list[VerificationOutcomeItem]


class GraphUpdateResetResponse(BaseModel):
    status: str
    active_observed_edges: int
