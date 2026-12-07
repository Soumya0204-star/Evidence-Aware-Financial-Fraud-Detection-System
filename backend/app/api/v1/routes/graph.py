"""Temporal transaction graph exploration and statistics API routes."""

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse

from app.api.deps import get_graph_service
from app.schemas.graph import (
    GraphBuildResponse,
    GraphStatisticsResponse,
    GraphStatusResponse,
    GraphSubgraphResponse,
    SampleSeedNodesResponse,
)
from app.services.graph_service import GraphService

router = APIRouter(prefix="/graph", tags=["Temporal Graph"])


@router.get(
    "/status",
    response_model=GraphStatusResponse,
    summary="Check Phase 2 temporal graph build status and schema",
)
def read_graph_status(
    service: GraphService = Depends(get_graph_service),
) -> GraphStatusResponse:
    return GraphStatusResponse(**service.get_status())


@router.post(
    "/build",
    response_model=GraphBuildResponse,
    summary="Build NetworkX and PyTorch Geometric temporal graph snapshots",
)
def trigger_graph_build(
    service: GraphService = Depends(get_graph_service),
) -> GraphBuildResponse:
    return GraphBuildResponse(**service.build_graph())


@router.get(
    "/statistics",
    response_model=GraphStatisticsResponse,
    summary="Retrieve global, split-level, degree, component, and temporal growth statistics",
)
def read_graph_statistics(
    service: GraphService = Depends(get_graph_service),
) -> GraphStatisticsResponse:
    return GraphStatisticsResponse(**service.get_statistics())


@router.get(
    "/sample-nodes",
    response_model=SampleSeedNodesResponse,
    summary="List representative connected transaction IDs for quick graph exploration",
)
def read_sample_seed_nodes(
    limit: int = Query(default=12, ge=3, le=30),
    service: GraphService = Depends(get_graph_service),
) -> SampleSeedNodesResponse:
    return SampleSeedNodesResponse(**service.get_sample_seeds(limit=limit))


@router.get(
    "/neighborhood/{tx_id}",
    response_model=GraphSubgraphResponse,
    summary="Retrieve k-hop neighborhood around a transaction with optional temporal cutoff",
)
def read_transaction_neighborhood(
    tx_id: int,
    hops: int = Query(default=2, ge=1, le=3),
    max_nodes: int = Query(default=100, ge=10, le=250),
    max_timestep: int | None = Query(default=None, ge=1),
    service: GraphService = Depends(get_graph_service),
) -> GraphSubgraphResponse:
    return GraphSubgraphResponse(
        **service.get_neighborhood(
            tx_id=tx_id,
            hops=hops,
            max_nodes=max_nodes,
            max_timestep=max_timestep,
        )
    )


@router.get(
    "/snapshots/{timestep}",
    response_model=GraphSubgraphResponse,
    summary="Retrieve snapshot subgraph and summary metrics for a specific timestep",
)
def read_timestep_snapshot(
    timestep: int,
    max_nodes: int = Query(default=120, ge=10, le=250),
    service: GraphService = Depends(get_graph_service),
) -> GraphSubgraphResponse:
    return GraphSubgraphResponse(
        **service.get_snapshot(timestep=timestep, max_nodes=max_nodes)
    )


@router.get(
    "/figures/{figure_name}",
    summary="Serve generated Phase 2 graph visualization PNGs",
)
def read_graph_figure(
    figure_name: str,
    service: GraphService = Depends(get_graph_service),
) -> FileResponse:
    return FileResponse(path=service.get_figure_path(figure_name), media_type="image/png")
