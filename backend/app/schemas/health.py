"""Schemas for API health checks, database status, and system overview."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class DatabaseHealthSchema(BaseModel):
    """Database connectivity status returned by health endpoints."""

    connected: bool
    dialect: str
    latency_ms: float | None = None
    server_version: str | None = None
    error: str | None = None


class MLEngineBoundarySchema(BaseModel):
    """Status of the modular ML engine boundary package."""

    available: bool
    package: str = "ml_engine"
    version: str | None = None
    phase: str | None = None
    models_initialized: bool = False
    submodules: list[str] = Field(default_factory=list)


class LivenessResponse(BaseModel):
    """Lightweight API liveness probe response."""

    status: Literal["ok"]
    service: str
    version: str
    timestamp: datetime


class HealthCheckResponse(BaseModel):
    """Comprehensive backend and database health check response."""

    status: Literal["healthy", "degraded"]
    service: str
    environment: str
    version: str
    timestamp: datetime
    database: DatabaseHealthSchema
    ml_engine: MLEngineBoundarySchema


class ModuleStatusItem(BaseModel):
    """Metadata describing a planned or active system module."""

    key: str
    name: str
    route: str
    target_phase: str
    status: Literal["active", "scaffolded", "planned"]
    description: str


class SystemOverviewResponse(BaseModel):
    """Live system architecture and module readiness payload for the Overview page."""

    health: HealthCheckResponse
    database_target: str
    cors_origins: list[str]
    modules: list[ModuleStatusItem]

