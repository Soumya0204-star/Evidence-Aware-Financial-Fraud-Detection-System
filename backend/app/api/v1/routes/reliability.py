"""FastAPI routes for Phase 7 evidence reliability assessment."""

from typing import Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse

from app.api.deps import get_reliability_service
from app.schemas.reliability import (
    NodeReliabilityListResponse,
    ReliabilityAssessRequest,
    ReliabilityAssessResponse,
    ReliabilityReportResponse,
    ReliabilityStatusResponse,
    TransactionReliabilityDetailResponse,
)
from app.services.reliability_service import ReliabilityService

router = APIRouter(prefix="/reliability", tags=["Evidence Reliability"])


@router.get(
    "/status",
    response_model=ReliabilityStatusResponse,
    summary="Check Phase 7 evidence reliability readiness",
)
def read_reliability_status(
    service: ReliabilityService = Depends(get_reliability_service),
) -> ReliabilityStatusResponse:
    return ReliabilityStatusResponse(**service.get_status())


@router.post(
    "/assess",
    response_model=ReliabilityAssessResponse,
    summary="Run evidence coverage, perturbation stability, and calibration assessment",
)
def run_reliability_assessment(
    payload: ReliabilityAssessRequest | None = None,
    service: ReliabilityService = Depends(get_reliability_service),
) -> ReliabilityAssessResponse:
    req = payload or ReliabilityAssessRequest()
    return ReliabilityAssessResponse(**service.assess(model_key=req.model_key))


@router.get(
    "/report",
    response_model=ReliabilityReportResponse,
    summary="Retrieve Phase 7 calibration, explanation stability, and missingness comparison report",
)
def read_reliability_report(
    service: ReliabilityService = Depends(get_reliability_service),
) -> ReliabilityReportResponse:
    return ReliabilityReportResponse(**service.get_report())


@router.get(
    "/figures/{figure_name}",
    summary="Serve generated Phase 7 reliability PNG visualizations",
)
def read_reliability_figure(
    figure_name: str,
    service: ReliabilityService = Depends(get_reliability_service),
) -> FileResponse:
    return FileResponse(path=service.get_figure_path(figure_name), media_type="image/png")


@router.get(
    "/transactions",
    response_model=NodeReliabilityListResponse,
    summary="Filter transactions by reliability tier, risk/reliability quadrant, and missing-edge dependence",
)
def list_reliability_transactions(
    tier: Literal["high", "medium", "low"] | None = Query(default=None),
    quadrant: Literal[
        "high_risk_high_reliability",
        "high_risk_low_reliability",
        "low_risk_high_reliability",
        "low_risk_low_reliability",
    ] | None = Query(default=None),
    split: Literal["train", "val", "test"] | None = Query(default=None),
    dependent_only: bool = Query(default=False),
    tx_id: int | None = Query(default=None, ge=0),
    sort_by: Literal[
        "high_risk_low_reliability",
        "lowest_reliability",
        "highest_risk",
    ] = Query(default="high_risk_low_reliability"),
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    service: ReliabilityService = Depends(get_reliability_service),
) -> NodeReliabilityListResponse:
    return NodeReliabilityListResponse(
        **service.list_transactions(
            tier=tier,
            quadrant=quadrant,
            split=split,
            dependent_only=dependent_only,
            tx_id=tx_id,
            sort_by=sort_by,
            limit=limit,
            offset=offset,
        )
    )


@router.get(
    "/transactions/{tx_id}",
    response_model=TransactionReliabilityDetailResponse,
    summary="Inspect reliability decomposition and supporting graph region for a transaction",
)
def read_transaction_reliability_detail(
    tx_id: int,
    service: ReliabilityService = Depends(get_reliability_service),
) -> TransactionReliabilityDetailResponse:
    return TransactionReliabilityDetailResponse(
        **service.get_transaction_detail(tx_id=tx_id)
    )
