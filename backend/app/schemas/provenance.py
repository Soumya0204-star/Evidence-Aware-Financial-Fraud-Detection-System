"""Pydantic schemas for Phase 6 partial observability and provenance APIs."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class ProvenanceDisclosureSchema(BaseModel):
    is_simulated: bool
    dataset_source: str
    note: str


class ProvenanceArtifactsSchema(BaseModel):
    reference_graph: str | None = None
    observed_graph: str | None = None
    provenance_ledger_csv: str | None = None
    report_json: str | None = None


class ProvenanceStatusResponse(BaseModel):
    phase2_ready: bool
    phase4_ready: bool
    provenance_ready: bool
    generated_at: str | None = None
    active_mechanism: str | None = None
    active_missing_rate: float | None = None
    supported_mechanisms: list[str]
    supported_missing_rates: list[float]
    supported_states: list[str]
    disclosure: ProvenanceDisclosureSchema
    artifacts: ProvenanceArtifactsSchema


class ProvenanceSimulateRequest(BaseModel):
    mechanism: Literal["random", "temporal_delay", "selective_regional"] = "selective_regional"
    missing_rate: float = Field(default=0.20, ge=0.0, le=0.90)
    run_benchmark: bool = Field(
        default=False,
        description="Whether to re-run the multi-rate GNN benchmark sweep across all mechanisms.",
    )


class ProvenanceSimulateResponse(BaseModel):
    status: str
    message: str
    report: dict[str, Any]


class ProvenanceReportResponse(BaseModel):
    available: bool
    report: dict[str, Any] | None = None


class ProvenanceEdgeItem(BaseModel):
    edge_id: str
    src_tx_id: int
    dst_tx_id: int
    src_timestep: int
    dst_timestep: int
    effective_timestep: int
    split: str
    provenance_state: str
    in_observed_graph: bool
    source: str
    observation_time: int | None = None
    expected_arrival_time: int | None = None
    verification_state: str
    reason: str
    mechanism: str
    missing_rate: float
    is_simulated: bool


class ProvenanceEdgeListResponse(BaseModel):
    available: bool
    total_matching: int
    limit: int
    offset: int
    items: list[ProvenanceEdgeItem]


class ProvenanceEdgeDetailResponse(ProvenanceEdgeItem):
    disclosure: ProvenanceDisclosureSchema
