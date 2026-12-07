"""Schemas for Phase 12 system settings, unified dashboard, and transaction dossiers."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class DataProvenanceBoundarySchema(BaseModel):
    """Explicit separation between actual dataset measurements and simulated artifacts."""

    actual_dataset_components: list[str]
    simulated_components: list[str]
    auth_mode_note: str


class WorkbenchSettingsPayload(BaseModel):
    """Persisted operational parameters for analyst workbench."""

    default_capacity: int = Field(default=100, ge=10, le=5000)
    default_acquisition_budget: float = Field(default=15.0, ge=1.0, le=500.0)
    polling_interval_ms: int = Field(default=4000, ge=1000, le=60000)
    reliability_warning_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    auto_refresh_jobs: bool = Field(default=True)
    updated_by: str = Field(default="analyst_workbench", min_length=1, max_length=64)
    note: str = Field(default="", max_length=500)


class SystemSettingsHistoryEntry(BaseModel):
    """Historical audit record of workbench configuration updates."""

    id: int
    setting_key: str
    default_capacity: int
    default_acquisition_budget: float
    polling_interval_ms: int
    reliability_warning_threshold: float
    auto_refresh_jobs: bool
    updated_by: str
    note: str
    updated_at: datetime


class SystemSettingsResponse(BaseModel):
    """Combined non-secret runtime environment config and persisted workbench settings."""

    app_name: str
    app_env: str
    app_version: str
    api_v1_prefix: str
    database_target: str
    cors_origins: list[str]
    workbench: WorkbenchSettingsPayload
    last_updated_at: datetime | None = None
    data_boundaries: DataProvenanceBoundarySchema
    recent_changes: list[SystemSettingsHistoryEntry] = Field(default_factory=list)


class PersistenceCountsSchema(BaseModel):
    """Live row counts across PostgreSQL/SQLAlchemy audit and feedback tables."""

    dataset_ingestion_runs: int = 0
    acquisition_runs: int = 0
    acquisition_events: int = 0
    graph_update_runs: int = 0
    graph_update_outcomes: int = 0
    investigation_feedback: int = 0
    background_jobs: int = 0
    settings_audit_entries: int = 0


class DashboardSummaryResponse(BaseModel):
    """Aggregated cross-phase summary computed from persisted reports and DB tables."""

    generated_at: datetime
    pipeline_readiness: dict[str, bool]
    dataset_summary: dict[str, Any]
    graph_summary: dict[str, Any]
    model_summary: dict[str, Any]
    group_summary: dict[str, Any]
    provenance_summary: dict[str, Any]
    reliability_summary: dict[str, Any]
    acquisition_summary: dict[str, Any]
    graph_update_summary: dict[str, Any]
    drift_summary: dict[str, Any]
    investigation_summary: dict[str, Any]
    persistence_counts: PersistenceCountsSchema
    data_boundaries: DataProvenanceBoundarySchema


class TransactionDossierResponse(BaseModel):
    """Unified multi-phase transaction investigation record aggregated in the backend."""

    tx_id: int
    found: bool
    record: dict[str, Any] | None = None
    gnn_predictions: list[dict[str, Any]] = Field(default_factory=list)
    baseline_predictions: list[dict[str, Any]] = Field(default_factory=list)
    reliability: dict[str, Any] | None = None
    cold_start_drift: dict[str, Any] | None = None
    investigation_case: dict[str, Any] | None = None
    data_origins: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
