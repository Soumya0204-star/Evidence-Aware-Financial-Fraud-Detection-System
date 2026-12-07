"""FastAPI routes for Phase 9 verified incremental graph updates and job polling."""

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.deps import get_db_session, get_graph_update_service
from app.schemas.graph_updates import (
    GraphUpdateBenchmarkRequest,
    GraphUpdateBenchmarkResponse,
    GraphUpdateHistoryResponse,
    GraphUpdateJobStatusResponse,
    GraphUpdateReportResponse,
    GraphUpdateResetResponse,
    GraphUpdateStatusResponse,
    GraphUpdateSubmitRequest,
    GraphUpdateSubmitResponse,
)
from app.services.graph_update_service import GraphUpdateService

router = APIRouter(prefix="/graph-updates", tags=["Verified Graph Updates"])


@router.get(
    "/status",
    response_model=GraphUpdateStatusResponse,
    summary="Check Phase 9 incremental graph update readiness and architectural note",
)
def read_updates_status(
    service: GraphUpdateService = Depends(get_graph_update_service),
) -> GraphUpdateStatusResponse:
    return GraphUpdateStatusResponse(**service.get_status())


@router.post(
    "/benchmark",
    response_model=GraphUpdateBenchmarkResponse,
    summary="Run synchronous graph-size & update-volume benchmarks",
)
def run_updates_benchmark(
    payload: GraphUpdateBenchmarkRequest | None = None,
    service: GraphUpdateService = Depends(get_graph_update_service),
) -> GraphUpdateBenchmarkResponse:
    req = payload or GraphUpdateBenchmarkRequest()
    return GraphUpdateBenchmarkResponse(**service.run_benchmark_sync(model_key=req.model_key))


@router.post(
    "/benchmark/start",
    response_model=GraphUpdateJobStatusResponse,
    summary="Start long-running benchmark job with status polling",
)
def start_updates_benchmark_job(
    payload: GraphUpdateBenchmarkRequest | None = None,
    service: GraphUpdateService = Depends(get_graph_update_service),
) -> GraphUpdateJobStatusResponse:
    req = payload or GraphUpdateBenchmarkRequest()
    return GraphUpdateJobStatusResponse(**service.start_benchmark_job(model_key=req.model_key))


@router.get(
    "/jobs/{job_id}",
    response_model=GraphUpdateJobStatusResponse,
    summary="Poll background graph update benchmark job status",
)
def read_updates_job_status(
    job_id: str,
    service: GraphUpdateService = Depends(get_graph_update_service),
) -> GraphUpdateJobStatusResponse:
    return GraphUpdateJobStatusResponse(**service.get_job_status(job_id))


@router.get(
    "/report",
    response_model=GraphUpdateReportResponse,
    summary="Retrieve Phase 9 incremental vs. full recomputation benchmark report",
)
def read_updates_report(
    service: GraphUpdateService = Depends(get_graph_update_service),
) -> GraphUpdateReportResponse:
    return GraphUpdateReportResponse(**service.get_report())


@router.get(
    "/figures/{figure_name}",
    summary="Serve generated Phase 9 benchmark PNG figure",
)
def read_updates_figure(
    figure_name: str,
    service: GraphUpdateService = Depends(get_graph_update_service),
) -> FileResponse:
    return FileResponse(path=service.get_figure_path(figure_name), media_type="image/png")


@router.post(
    "/submit",
    response_model=GraphUpdateSubmitResponse,
    summary="Verify submitted evidence records and execute incremental k-hop GNN recomputation",
)
def submit_verified_graph_updates(
    payload: GraphUpdateSubmitRequest | None = None,
    db: Session = Depends(get_db_session),
    service: GraphUpdateService = Depends(get_graph_update_service),
) -> GraphUpdateSubmitResponse:
    req = payload or GraphUpdateSubmitRequest()
    raw_records = (
        [r.model_dump() for r in req.records] if req.records is not None else None
    )
    return GraphUpdateSubmitResponse(
        **service.submit_updates(
            db=db,
            records=raw_records,
            sample_valid_count=req.sample_valid_count,
            include_invalid_demo=req.include_invalid_demo,
            verify_full_equivalence=req.verify_full_equivalence,
            model_key=req.model_key,
        )
    )


@router.get(
    "/history",
    response_model=GraphUpdateHistoryResponse,
    summary="Retrieve persisted verified graph update runs and per-record validation outcomes",
)
def read_updates_history(
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db_session),
    service: GraphUpdateService = Depends(get_graph_update_service),
) -> GraphUpdateHistoryResponse:
    return GraphUpdateHistoryResponse(**service.get_history(db=db, limit=limit))


@router.post(
    "/reset",
    response_model=GraphUpdateResetResponse,
    summary="Reset working updated graph back to Phase 6 baseline",
)
def reset_updates_state(
    service: GraphUpdateService = Depends(get_graph_update_service),
) -> GraphUpdateResetResponse:
    return GraphUpdateResetResponse(**service.reset_workspace())
