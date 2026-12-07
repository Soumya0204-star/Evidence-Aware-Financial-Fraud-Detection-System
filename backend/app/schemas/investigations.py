"""Pydantic schemas for Phase 11 evidence-aware investigation prioritisation APIs."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class InvestigationStatusResponse(BaseModel):
    inputs_ready: bool
    investigations_ready: bool
    generated_at: str | None = None
    default_capacity: int
    exposure_supported: bool
    decision_support_disclaimer: str
    exposure_note: str
    artifacts: dict[str, str | None]


class InvestigationPrioritiseResponse(BaseModel):
    status: str
    message: str
    report: dict[str, Any]


class InvestigationReportResponse(BaseModel):
    available: bool
    report: dict[str, Any] | None = None


class InvestigationCaseItem(BaseModel):
    case_id: str
    tx_id: int
    timestep: int
    split: str
    priority_rank: int
    priority_score: float
    fraud_probability: float
    evidence_reliability_score: float
    evidence_completeness: float
    evidence_improvement_potential: float
    non_observed_incident_edges: int
    suspicious_groups: list[str]
    exposure_supported: bool
    financial_exposure: float | None = None
    recommended_action: str
    priority_reason: str


class InvestigationCaseListResponse(BaseModel):
    available: bool
    total_matching: int
    limit: int
    offset: int
    items: list[InvestigationCaseItem]


class InvestigatorFeedbackRequest(BaseModel):
    case_id: str
    tx_id: int
    disposition: Literal[
        "confirmed_suspicious_pattern",
        "false_positive_benign",
        "insufficient_evidence_defer",
        "needs_more_evidence",
    ]
    confidence: float = Field(default=0.80, ge=0.0, le=1.0)
    analyst_id: str = "analyst_sim_01"
    notes: str = ""
    is_validated: bool = False
    provenance: str = "simulated_analyst_review_ui"


class InvestigatorFeedbackItem(BaseModel):
    feedback_id: str
    created_at: str
    case_id: str
    tx_id: int
    disposition: str
    confidence: float
    analyst_id: str
    notes: str
    is_validated: bool
    provenance: str
    is_simulated: bool


class InvestigationCaseDetailResponse(InvestigationCaseItem):
    decision_support_disclaimer: str
    exposure_note: str
    feedback_history: list[InvestigatorFeedbackItem]


class InvestigationHistoryResponse(BaseModel):
    total_feedback: int
    validated_count: int
    items: list[InvestigatorFeedbackItem]
