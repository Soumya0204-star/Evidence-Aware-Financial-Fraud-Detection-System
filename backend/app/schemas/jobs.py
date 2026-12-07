"""Pydantic schemas for Phase 12 background job orchestration and WebSocket monitoring."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

JobStatus = Literal["queued", "running", "completed", "failed"]


class JobCatalogEntry(BaseModel):
    """Metadata describing an executable background ML/graph pipeline job."""

    job_type: str
    title: str
    phase: str
    description: str
    estimated_duration: str


class JobCatalogResponse(BaseModel):
    """Catalog of supported asynchronous pipeline tasks."""

    jobs: list[JobCatalogEntry]


class JobEnqueueRequest(BaseModel):
    """Request to launch an asynchronous background pipeline job."""

    job_type: str = Field(..., min_length=2, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)
    triggered_by: str = Field(default="analyst_workbench", max_length=64)


class BackgroundJobItem(BaseModel):
    """Serialized state of a persisted background job."""

    job_id: str
    job_type: str
    title: str
    status: str
    progress_pct: float
    current_stage: str
    params: dict[str, Any] = Field(default_factory=dict)
    result_summary: dict[str, Any] | None = None
    error_message: str | None = None
    triggered_by: str
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    updated_at: datetime


class JobListResponse(BaseModel):
    """Paginated/filtered list of background pipeline jobs."""

    total: int
    active_count: int
    items: list[BackgroundJobItem]
