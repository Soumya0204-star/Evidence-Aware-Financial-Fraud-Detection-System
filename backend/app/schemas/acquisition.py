"""Pydantic schemas for Phase 8 provenance-aware selective evidence acquisition APIs."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class AcquisitionArtifactsSchema(BaseModel):
    candidates_csv: str | None = None
    report_json: str | None = None


class AcquisitionStatusResponse(BaseModel):
    inputs_ready: bool
    acquisition_ready: bool
    generated_at: str | None = None
    default_budget: float
    cost_weights: dict[str, float]
    active_requests_executed: int
    artifacts: AcquisitionArtifactsSchema


class AcquisitionBenchmarkRequest(BaseModel):
    model_key: Literal["gat", "graphsage"] = "gat"


class AcquisitionBenchmarkResponse(BaseModel):
    status: str
    message: str
    report: dict[str, Any]


class AcquisitionReportResponse(BaseModel):
    available: bool
    report: dict[str, Any] | None = None


class AcquisitionCandidateItem(BaseModel):
    edge_id: str
    src_tx_id: int
    dst_tx_id: int
    timestep: int
    split: str
    provenance_state: str
    affected_groups: list[str]
    max_endpoint_risk: float
    min_endpoint_reliability: float
    expected_delta_q: float
    retrieval_cost: float
    utility_per_cost: float
    selection_reason: str


class AcquisitionCandidateListResponse(BaseModel):
    available: bool
    total_matching: int
    limit: int
    offset: int
    items: list[AcquisitionCandidateItem]


class AcquisitionExecuteRequest(BaseModel):
    strategy: Literal[
        "selective_reliability_aware",
        "highest_risk_region",
        "fixed_priority",
        "random",
    ] = "selective_reliability_aware"
    budget: float = Field(default=50.0, gt=0.0, le=1000.0)
    formulation: Literal[
        "submodular_ratio",
        "cost_normalized_ratio",
        "lagrangian_penalized",
        "reliability_only_ratio",
    ] = "submodular_ratio"
    model_key: Literal["gat", "graphsage"] = "gat"


class AcquisitionEventItem(BaseModel):
    edge_id: str
    src_tx_id: int
    dst_tx_id: int
    prior_state: str
    cost: float
    expected_delta_q: float
    utility_per_cost: float
    verified: bool
    verification_message: str
    selection_reason: str
    affected_groups: str


class AcquisitionExecuteResponse(BaseModel):
    run_id: str
    strategy: str
    formulation: str
    budget: float
    requests_executed: int
    verified_count: int
    rejected_count: int
    total_cost: float
    touched_nodes_count: int
    touched_reliability_gain: float
    cumulative_reliability_gain: float
    mean_reliability_gain: float
    coverage_gain: float
    hr_lr_reduction: int
    brier_reduction: float
    quality_gain_per_request: float
    quality_gain_per_cost: float
    before_metrics: dict[str, Any]
    after_metrics: dict[str, Any]
    events: list[AcquisitionEventItem]


class AcquisitionRunSummary(BaseModel):
    run_id: str
    created_at: str
    strategy: str
    formulation: str
    budget: float
    requests_executed: int
    verified_count: int
    rejected_count: int
    total_cost: float
    cumulative_reliability_gain: float
    touched_reliability_gain: float
    hr_lr_reduction: int
    before_mean_reliability: float
    after_mean_reliability: float


class AcquisitionHistoryResponse(BaseModel):
    runs: list[AcquisitionRunSummary]
    recent_events: list[AcquisitionEventItem]


class AcquisitionResetResponse(BaseModel):
    status: str
    remaining_candidates: int
    baseline_metrics: dict[str, Any]
