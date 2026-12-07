"""FastAPI routes for Phase 8 provenance-aware selective evidence acquisition."""

from typing import Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.deps import get_acquisition_service, get_db_session
from app.schemas.acquisition import (
    AcquisitionBenchmarkRequest,
    AcquisitionBenchmarkResponse,
    AcquisitionCandidateListResponse,
    AcquisitionExecuteRequest,
    AcquisitionExecuteResponse,
    AcquisitionHistoryResponse,
    AcquisitionReportResponse,
    AcquisitionResetResponse,
    AcquisitionStatusResponse,
)
from app.services.acquisition_service import AcquisitionService

router = APIRouter(prefix="/acquisition", tags=["Evidence Acquisition"])


@router.get(
    "/status",
    response_model=AcquisitionStatusResponse,
    summary="Check Phase 8 evidence acquisition readiness",
)
def read_acquisition_status(
    service: AcquisitionService = Depends(get_acquisition_service),
) -> AcquisitionStatusResponse:
    return AcquisitionStatusResponse(**service.get_status())


@router.post(
    "/benchmark",
    response_model=AcquisitionBenchmarkResponse,
    summary="Run multi-strategy, multi-budget, and ablation acquisition experiments",
)
def run_acquisition_benchmark(
    payload: AcquisitionBenchmarkRequest | None = None,
    service: AcquisitionService = Depends(get_acquisition_service),
) -> AcquisitionBenchmarkResponse:
    req = payload or AcquisitionBenchmarkRequest()
    return AcquisitionBenchmarkResponse(**service.run_benchmark(model_key=req.model_key))


@router.get(
    "/report",
    response_model=AcquisitionReportResponse,
    summary="Retrieve Phase 8 strategy comparison and ablation benchmark report",
)
def read_acquisition_report(
    service: AcquisitionService = Depends(get_acquisition_service),
) -> AcquisitionReportResponse:
    return AcquisitionReportResponse(**service.get_report())


@router.get(
    "/figures/{figure_name}",
    summary="Serve generated Phase 8 PNG visualizations",
)
def read_acquisition_figure(
    figure_name: str,
    service: AcquisitionService = Depends(get_acquisition_service),
) -> FileResponse:
    return FileResponse(path=service.get_figure_path(figure_name), media_type="image/png")


@router.get(
    "/candidates",
    response_model=AcquisitionCandidateListResponse,
    summary="Inspect candidate missing/delayed/unverified edges ranked by utility per cost",
)
def list_acquisition_candidates(
    state: Literal["missing", "delayed", "unverified"] | None = Query(default=None),
    split: Literal["train", "val", "test"] | None = Query(default=None),
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    service: AcquisitionService = Depends(get_acquisition_service),
) -> AcquisitionCandidateListResponse:
    return AcquisitionCandidateListResponse(
        **service.list_candidates(state=state, split=split, limit=limit, offset=offset)
    )


@router.post(
    "/execute",
    response_model=AcquisitionExecuteResponse,
    summary="Execute simulated budgeted retrieval, verify records, update observed graph, and persist history",
)
def execute_simulated_retrieval(
    payload: AcquisitionExecuteRequest | None = None,
    db: Session = Depends(get_db_session),
    service: AcquisitionService = Depends(get_acquisition_service),
) -> AcquisitionExecuteResponse:
    req = payload or AcquisitionExecuteRequest()
    return AcquisitionExecuteResponse(
        **service.execute_retrieval(
            db=db,
            strategy=req.strategy,
            budget=req.budget,
            formulation=req.formulation,
            model_key=req.model_key,
        )
    )


@router.get(
    "/history",
    response_model=AcquisitionHistoryResponse,
    summary="Retrieve persisted evidence acquisition runs and verification logs from PostgreSQL",
)
def read_acquisition_history(
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db_session),
    service: AcquisitionService = Depends(get_acquisition_service),
) -> AcquisitionHistoryResponse:
    return AcquisitionHistoryResponse(**service.get_history(db=db, limit=limit))


@router.post(
    "/reset",
    response_model=AcquisitionResetResponse,
    summary="Reset working observed graph and candidate list back to Phase 6/7 baseline",
)
def reset_acquisition_state(
    service: AcquisitionService = Depends(get_acquisition_service),
) -> AcquisitionResetResponse:
    return AcquisitionResetResponse(**service.reset_workspace())
