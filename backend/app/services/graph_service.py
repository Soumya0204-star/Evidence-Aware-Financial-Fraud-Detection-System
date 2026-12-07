"""Service layer bridging FastAPI graph routes with ml_engine.graph_builder."""

from pathlib import Path
from typing import Any

from fastapi import HTTPException, status

from ml_engine.graph_builder import (
    GraphConstructionError,
    GraphNotBuiltError,
    Phase2Config,
    get_graph_status,
    get_sample_seed_nodes,
    load_graph_statistics,
    load_phase2_config,
    query_neighborhood,
    query_timestep_snapshot,
    run_phase2_pipeline,
)

ALLOWED_GRAPH_FIGURES = {
    "graph_temporal_growth.png",
    "graph_degree_distribution.png",
    "graph_sample_subgraph.png",
}


class GraphService:
    """Handles graph construction triggers, stats retrieval, and neighborhood queries."""

    def __init__(self, config: Phase2Config | None = None) -> None:
        self._config = config or load_phase2_config()

    def get_status(self) -> dict[str, Any]:
        return get_graph_status(self._config)

    def build_graph(self) -> dict[str, Any]:
        try:
            report = run_phase2_pipeline(self._config)
        except GraphConstructionError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "code": "GRAPH_BUILD_FAILED",
                    "message": str(exc),
                },
            ) from exc

        return {
            "status": "completed",
            "message": "Phase 2 temporal NetworkX and PyG graphs built successfully.",
            "global_statistics": report["global_statistics"],
            "snapshot_count": len(report["temporal_growth"]),
        }

    def get_statistics(self) -> dict[str, Any]:
        stats = load_graph_statistics(self._config)
        return {"available": stats is not None, "statistics": stats}

    def get_neighborhood(
        self,
        tx_id: int,
        hops: int = 2,
        max_nodes: int = 100,
        max_timestep: int | None = None,
    ) -> dict[str, Any]:
        try:
            return query_neighborhood(
                config=self._config,
                tx_id=tx_id,
                hops=hops,
                max_nodes=max_nodes,
                max_timestep=max_timestep,
            )
        except GraphNotBuiltError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "GRAPH_NOT_BUILT", "message": str(exc)},
            ) from exc
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "TRANSACTION_NOT_IN_GRAPH", "message": str(exc)},
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={"code": "TEMPORAL_CUTOFF_VIOLATION", "message": str(exc)},
            ) from exc

    def get_snapshot(self, timestep: int, max_nodes: int = 120) -> dict[str, Any]:
        try:
            return query_timestep_snapshot(
                config=self._config,
                timestep=timestep,
                max_nodes=max_nodes,
            )
        except GraphNotBuiltError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "GRAPH_NOT_BUILT", "message": str(exc)},
            ) from exc
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "SNAPSHOT_NOT_FOUND", "message": str(exc)},
            ) from exc

    def get_sample_seeds(self, limit: int = 12) -> dict[str, Any]:
        try:
            seeds = get_sample_seed_nodes(config=self._config, limit=limit)
            return {"available": True, "seeds": seeds}
        except GraphNotBuiltError:
            return {"available": False, "seeds": []}

    def get_figure_path(self, figure_name: str) -> Path:
        if figure_name not in ALLOWED_GRAPH_FIGURES:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "FIGURE_NOT_FOUND", "message": f"Unknown graph figure '{figure_name}'."},
            )
        path = self._config.figures_dir / figure_name
        if not path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "FIGURE_NOT_GENERATED", "message": "Graph figure not generated yet."},
            )
        return path
