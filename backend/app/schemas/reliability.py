"""Pydantic schemas for Phase 7 evidence reliability assessment APIs."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class ReliabilityArtifactsSchema(BaseModel):
    node_reliability_csv: str | None = None
    report_json: str | None = None


class ReliabilityStatusResponse(BaseModel):
    inputs_ready: bool
    reliability_ready: bool
    generated_at: str | None = None
    model_key: str | None = None
    num_perturbations: int | None = None
    artifacts: ReliabilityArtifactsSchema


class ReliabilityAssessRequest(BaseModel):
    model_key: Literal["gat", "graphsage"] = "gat"


class ReliabilityAssessResponse(BaseModel):
    status: str
    message: str
    report: dict[str, Any]


class ReliabilityReportResponse(BaseModel):
    available: bool
    report: dict[str, Any] | None = None


class NodeReliabilityItem(BaseModel):
    tx_id: int
    timestep: int
    split: str
    true_label: str
    fraud_probability: float
    predicted_illicit: bool
    evidence_reliability_score: float
    reliability_tier: str
    risk_reliability_quadrant: str
    coverage_score: float
    coverage_1hop: float
    coverage_2hop: float
    stability_score: float
    structural_support: float
    prob_std: float
    prob_range: float
    perturbation_flip_rate: float
    observed_incident_edges: int
    missing_incident_edges: int
    delayed_incident_edges: int
    unverified_incident_edges: int
    dependent_on_incomplete_edges: bool
    reliability_reason: str


class NodeReliabilityListResponse(BaseModel):
    available: bool
    total_matching: int
    limit: int
    offset: int
    items: list[NodeReliabilityItem]


class SupportingRegionNodeSchema(BaseModel):
    tx_id: int
    timestep: int
    true_label: str
    fraud_probability: float
    evidence_reliability_score: float
    reliability_tier: str
    is_center: bool


class SupportingRegionEdgeSchema(BaseModel):
    edge_id: str
    src_tx_id: int
    dst_tx_id: int
    provenance_state: str
    verification_state: str
    reason: str
    is_simulated: bool


class SupportingRegionSchema(BaseModel):
    center_tx_id: int
    nodes: list[SupportingRegionNodeSchema]
    edges: list[SupportingRegionEdgeSchema]


class TransactionReliabilityDetailResponse(NodeReliabilityItem):
    supporting_region: SupportingRegionSchema
