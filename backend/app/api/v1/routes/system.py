"""Phase 12 system settings and cross-phase dashboard summary routes."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_db_session, get_system_ops_service
from app.schemas.system_ops import (
    DashboardSummaryResponse,
    SystemSettingsResponse,
    WorkbenchSettingsPayload,
)
from app.services.system_service import SystemOpsService

router = APIRouter(prefix="/system", tags=["System & Operations"])


@router.get(
    "/dashboard",
    response_model=DashboardSummaryResponse,
    summary="Aggregate real cross-phase metrics and DB counts for the Overview Dashboard",
)
def read_system_dashboard(
    db: Session = Depends(get_db_session),
    service: SystemOpsService = Depends(get_system_ops_service),
) -> DashboardSummaryResponse:
    return DashboardSummaryResponse(**service.get_dashboard_summary(db=db))


@router.get(
    "/settings",
    response_model=SystemSettingsResponse,
    summary="Retrieve runtime configuration, data boundaries, and persisted workbench settings",
)
def read_system_settings(
    db: Session = Depends(get_db_session),
    service: SystemOpsService = Depends(get_system_ops_service),
) -> SystemSettingsResponse:
    return SystemSettingsResponse(**service.get_settings_view(db=db))


@router.put(
    "/settings",
    response_model=SystemSettingsResponse,
    summary="Update and persist analyst workbench settings in PostgreSQL",
)
def update_system_settings(
    payload: WorkbenchSettingsPayload,
    db: Session = Depends(get_db_session),
    service: SystemOpsService = Depends(get_system_ops_service),
) -> SystemSettingsResponse:
    return SystemSettingsResponse(
        **service.update_workbench_settings(db=db, payload=payload.model_dump())
    )
