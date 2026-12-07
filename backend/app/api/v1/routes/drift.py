"""FastAPI routes for Phase 10 temporal drift monitoring and cold-start assessment."""

from typing import Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse

from app.api.deps import get_drift_service
from app.schemas.drift import (
    ColdStartListResponse,
    DriftAnalyzeResponse,
    DriftReportResponse,
    DriftStatusResponse,
)
from app.services.drift_service import DriftService

router = APIRouter(prefix="/drift", tags=["Drift & Cold-Start"])


@router.get(
    "/status",
    response_model=DriftStatusResponse,
    summary="Check Phase 10 drift monitoring and cold-start analysis readiness",
)
def read_drift_status(
    service: DriftService = Depends(get_drift_service),
) -> DriftStatusResponse:
    return DriftStatusResponse(**service.get_status())


@router.post(
    "/analyze",
    response_model=DriftAnalyzeResponse,
    summary="Run ADWIN/Page-Hinkley drift detection, adaptation strategies, and cold-start evaluation",
)
def run_drift_analysis(
    service: DriftService = Depends(get_drift_service),
) -> DriftAnalyzeResponse:
    return DriftAnalyzeResponse(**service.run_analysis())


@router.get(
    "/report",
    response_model=DriftReportResponse,
    summary="Retrieve Phase 10 drift timeline, controlled experiments, and cold-start report",
)
def read_drift_report(
    service: DriftService = Depends(get_drift_service),
) -> DriftReportResponse:
    return DriftReportResponse(**service.get_report())


@router.get(
    "/cold-start",
    response_model=ColdStartListResponse,
    summary="Filter zero-history and low-history cold-start node assessments",
)
def list_cold_start_nodes(
    history_tier: Literal["zero_history", "low_history", "established"] | None = Query(
        default=None
    ),
    assessment_status: Literal[
        "high_risk_evidenced",
        "high_risk_low_evidence",
        "inconclusive_low_evidence",
        "low_risk_evidenced",
    ] | None = Query(default=None),
    split: Literal["train", "val", "test"] | None = Query(default=None),
    tx_id: int | None = Query(default=None, ge=0),
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    service: DriftService = Depends(get_drift_service),
) -> ColdStartListResponse:
    return ColdStartListResponse(
        **service.list_cold_start(
            history_tier=history_tier,
            assessment_status=assessment_status,
            split=split,
            tx_id=tx_id,
            limit=limit,
            offset=offset,
        )
    )


@router.get(
    "/figures/{figure_name}",
    summary="Serve generated Phase 10 drift & cold-start PNG charts",
)
def read_drift_figure(
    figure_name: str,
    service: DriftService = Depends(get_drift_service),
) -> FileResponse:
    return FileResponse(path=service.get_figure_path(figure_name), media_type="image/png")
