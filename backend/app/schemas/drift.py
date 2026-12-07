"""Pydantic schemas for Phase 10 temporal drift monitoring and cold-start APIs."""

from typing import Any

from pydantic import BaseModel


class DriftStatusResponse(BaseModel):
    inputs_ready: bool
    drift_ready: bool
    generated_at: str | None = None
    cold_start_total: int | None = None
    adwin_alerts_count: int | None = None
    limitations: list[str]
    cold_start_note: str
    artifacts: dict[str, str | None]


class DriftAnalyzeResponse(BaseModel):
    status: str
    message: str
    report: dict[str, Any]


class DriftReportResponse(BaseModel):
    available: bool
    report: dict[str, Any] | None = None


class ColdStartNodeItem(BaseModel):
    tx_id: int
    timestep: int
    split: str
    observed_degree: int
    history_tier: str
    is_cold_start: bool
    evidence_availability_score: float
    evidence_reliability_score: float
    prob_gat: float
    prob_xgboost: float
    prob_cold_start_hybrid: float
    assessment_status: str
    uncertain_due_to_history: bool = False
    uncertainty_reason: str = ""


class ColdStartListResponse(BaseModel):
    available: bool
    total_matching: int
    limit: int
    offset: int
    items: list[ColdStartNodeItem]
