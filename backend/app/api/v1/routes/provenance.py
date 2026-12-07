"""FastAPI routes for Phase 6 partial observability and simulated provenance."""

from typing import Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse

from app.api.deps import get_provenance_service
from app.schemas.provenance import (
    ProvenanceEdgeDetailResponse,
    ProvenanceEdgeListResponse,
    ProvenanceReportResponse,
    ProvenanceSimulateRequest,
    ProvenanceSimulateResponse,
    ProvenanceStatusResponse,
)
from app.services.provenance_service import ProvenanceService

router = APIRouter(prefix="/provenance", tags=["Provenance & Observability"])


@router.get(
    "/status",
    response_model=ProvenanceStatusResponse,
    summary="Check Phase 6 partial observability readiness and active configuration",
)
def read_provenance_status(
    service: ProvenanceService = Depends(get_provenance_service),
) -> ProvenanceStatusResponse:
    return ProvenanceStatusResponse(**service.get_status())


@router.post(
    "/simulate",
    response_model=ProvenanceSimulateResponse,
    summary="Run or switch simulated partial observability scenario",
)
def run_provenance_simulation(
    payload: ProvenanceSimulateRequest,
    service: ProvenanceService = Depends(get_provenance_service),
) -> ProvenanceSimulateResponse:
    return ProvenanceSimulateResponse(
        **service.simulate(
            mechanism=payload.mechanism,
            missing_rate=payload.missing_rate,
            run_benchmark=payload.run_benchmark,
        )
    )


@router.get(
    "/report",
    response_model=ProvenanceReportResponse,
    summary="Retrieve Phase 6 observability benchmark and structural comparison report",
)
def read_provenance_report(
    service: ProvenanceService = Depends(get_provenance_service),
) -> ProvenanceReportResponse:
    return ProvenanceReportResponse(**service.get_report())


@router.get(
    "/figures/{figure_name}",
    summary="Serve generated Phase 6 observability PNG visualizations",
)
def read_provenance_figure(
    figure_name: str,
    service: ProvenanceService = Depends(get_provenance_service),
) -> FileResponse:
    return FileResponse(path=service.get_figure_path(figure_name), media_type="image/png")


@router.get(
    "/edges",
    response_model=ProvenanceEdgeListResponse,
    summary="Filter and inspect simulated provenance states across graph relationships",
)
def list_provenance_edges(
    state: Literal["observed", "missing", "delayed", "unverified"] | None = Query(default=None),
    split: Literal["train", "val", "test"] | None = Query(default=None),
    timestep: int | None = Query(default=None, ge=1),
    tx_id: int | None = Query(default=None, ge=0),
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    service: ProvenanceService = Depends(get_provenance_service),
) -> ProvenanceEdgeListResponse:
    return ProvenanceEdgeListResponse(
        **service.list_edges(
            state=state,
            split=split,
            timestep=timestep,
            tx_id=tx_id,
            limit=limit,
            offset=offset,
        )
    )


@router.get(
    "/edges/{edge_id}",
    response_model=ProvenanceEdgeDetailResponse,
    summary="Inspect provenance metadata for a single relationship",
)
def read_provenance_edge_detail(
    edge_id: str,
    service: ProvenanceService = Depends(get_provenance_service),
) -> ProvenanceEdgeDetailResponse:
    return ProvenanceEdgeDetailResponse(**service.get_edge_detail(edge_id=edge_id))
