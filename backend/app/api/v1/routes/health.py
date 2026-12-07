"""Health check and system overview API endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import get_db_session, get_health_service
from app.db.health import check_database_health
from app.schemas.health import (
    DatabaseHealthSchema,
    HealthCheckResponse,
    LivenessResponse,
    SystemOverviewResponse,
)
from app.services.health_service import HealthService

router = APIRouter(tags=["System & Health"])


@router.get(
    "/health",
    response_model=HealthCheckResponse,
    summary="Comprehensive backend, database, and ML boundary health check",
)
def read_health(
    db: Session = Depends(get_db_session),
    service: HealthService = Depends(get_health_service),
) -> HealthCheckResponse:
    """Return live backend, PostgreSQL, and ML-engine boundary status."""
    return service.get_health(db)


@router.get(
    "/health/live",
    response_model=LivenessResponse,
    summary="FastAPI process liveness probe",
)
def read_liveness(
    service: HealthService = Depends(get_health_service),
) -> LivenessResponse:
    """Return immediate process liveness without querying external dependencies."""
    return service.get_liveness()


@router.get(
    "/health/db",
    response_model=DatabaseHealthSchema,
    summary="Strict PostgreSQL readiness check",
)
def read_database_health(
    db: Session = Depends(get_db_session),
) -> DatabaseHealthSchema:
    """Verify PostgreSQL connectivity and return HTTP 503 if unavailable."""
    result = check_database_health(db)
    payload = DatabaseHealthSchema(
        connected=result.connected,
        dialect=result.dialect,
        latency_ms=result.latency_ms,
        server_version=result.server_version,
        error=result.error,
    )
    if not result.connected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "DATABASE_UNAVAILABLE",
                "message": "PostgreSQL health check failed.",
                "details": result.error,
            },
        )
    return payload


@router.get(
    "/system/overview",
    response_model=SystemOverviewResponse,
    summary="System architecture overview and module readiness",
)
def read_system_overview(
    db: Session = Depends(get_db_session),
    service: HealthService = Depends(get_health_service),
) -> SystemOverviewResponse:
    """Return live system status alongside module phase metadata."""
    return service.get_system_overview(db)

