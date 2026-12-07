"""Pydantic schemas for Phase 5 suspicious group and fraud-ring analysis."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class GroupStatusResponse(BaseModel):
    inputs_ready: bool
    groups_ready: bool
    analyzed_at: str | None = None
    suspicious_group_count: int = 0
    control_group_count: int = 0
    explicit_group_labels_available: bool = False
    artifacts: dict[str, str | None]


class GroupAnalyzeResponse(BaseModel):
    status: str
    message: str
    report: dict[str, Any]


class GroupReportResponse(BaseModel):
    available: bool
    report: dict[str, Any] | None = None


class GroupSummaryItemSchema(BaseModel):
    group_id: str
    group_type: Literal["suspicious", "control"]
    split: str
    timestep_min: int
    timestep_max: int
    node_count: int
    edge_count: int
    group_risk_score: float
    risk_tier: Literal["high", "medium", "low"]
    features: dict[str, Any]
    posthoc_evaluation: dict[str, Any]
    evidence_reliability: dict[str, Any]


class GroupListResponse(BaseModel):
    available: bool
    total_matching: int
    limit: int
    offset: int
    items: list[GroupSummaryItemSchema]


class GroupMemberSchema(BaseModel):
    tx_id: int
    timestep: int
    split: str
    true_label: str
    is_labeled: bool
    prob_gat: float
    prob_graphsage: float
    prob_combined: float
    is_high_risk_node: bool
    in_degree: int
    out_degree: int


class GroupEdgeSchema(BaseModel):
    id: str
    source: int
    target: int
    is_high_risk_pair: bool


class GroupDetailResponse(GroupSummaryItemSchema):
    members: list[GroupMemberSchema] = Field(default_factory=list)
    edges: list[GroupEdgeSchema] = Field(default_factory=list)
