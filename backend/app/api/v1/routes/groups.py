"""Suspicious group and fraud-ring analysis FastAPI routes."""

from typing import Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse

from app.api.deps import get_group_service
from app.schemas.groups import (
    GroupAnalyzeResponse,
    GroupDetailResponse,
    GroupListResponse,
    GroupReportResponse,
    GroupStatusResponse,
)
from app.services.group_service import GroupAnalysisService

router = APIRouter(prefix="/groups", tags=["Suspicious Groups"])


@router.get(
    "/status",
    response_model=GroupStatusResponse,
    summary="Check Phase 5 suspicious group analysis readiness",
)
def read_groups_status(
    service: GroupAnalysisService = Depends(get_group_service),
) -> GroupStatusResponse:
    return GroupStatusResponse(**service.get_status())


@router.post(
    "/analyze",
    response_model=GroupAnalyzeResponse,
    summary="Run suspicious subgraph extraction, scoring, and evaluation",
)
def run_groups_analysis(
    service: GroupAnalysisService = Depends(get_group_service),
) -> GroupAnalyzeResponse:
    return GroupAnalyzeResponse(**service.run_analysis())


@router.get(
    "/report",
    response_model=GroupReportResponse,
    summary="Retrieve Phase 5 group evaluation metrics and group-vs-tx comparison",
)
def read_groups_report(
    service: GroupAnalysisService = Depends(get_group_service),
) -> GroupReportResponse:
    return GroupReportResponse(**service.get_report())


@router.get(
    "/figures/{figure_name}",
    summary="Serve generated Phase 5 suspicious group PNG visualizations",
)
def read_group_figure(
    figure_name: str,
    service: GroupAnalysisService = Depends(get_group_service),
) -> FileResponse:
    return FileResponse(path=service.get_figure_path(figure_name), media_type="image/png")


@router.get(
    "",
    response_model=GroupListResponse,
    summary="List ranked suspicious groups or benign control connected regions",
)
def list_suspicious_groups(
    group_type: Literal["suspicious", "control", "all"] = Query(default="suspicious"),
    split: Literal["train", "val", "test"] | None = Query(default=None),
    risk_tier: Literal["high", "medium", "low"] | None = Query(default=None),
    min_size: int | None = Query(default=None, ge=1),
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    service: GroupAnalysisService = Depends(get_group_service),
) -> GroupListResponse:
    return GroupListResponse(
        **service.list_groups(
            group_type=group_type,
            split=split,
            risk_tier=risk_tier,
            min_size=min_size,
            limit=limit,
            offset=offset,
        )
    )


@router.get(
    "/{group_id}",
    response_model=GroupDetailResponse,
    summary="Inspect a specific group's members, structural features, and subgraph edges",
)
def read_group_detail(
    group_id: str,
    service: GroupAnalysisService = Depends(get_group_service),
) -> GroupDetailResponse:
    return GroupDetailResponse(**service.get_detail(group_id=group_id))
