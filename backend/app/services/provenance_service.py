"""Service layer bridging FastAPI provenance routes with ml_engine.provenance."""

from pathlib import Path
from typing import Any

from fastapi import HTTPException, status

from ml_engine.provenance import (
    MissingnessMechanism,
    Phase6Config,
    ProvenanceDataNotReadyError,
    ProvenanceError,
    get_provenance_edge_detail,
    get_provenance_status,
    load_phase6_config,
    load_provenance_report,
    query_provenance_edges,
    run_phase6_provenance_pipeline,
)

ALLOWED_PROVENANCE_FIGURES = {
    "provenance_performance_degradation.png",
    "provenance_prediction_drift.png",
    "provenance_observed_vs_reference_structure.png",
}


class ProvenanceService:
    """Handles Phase 6 observability simulation, benchmark reports, and edge provenance queries."""

    def __init__(self, config: Phase6Config | None = None) -> None:
        self._config = config or load_phase6_config()

    def get_status(self) -> dict[str, Any]:
        return get_provenance_status(self._config)

    def simulate(
        self,
        mechanism: MissingnessMechanism,
        missing_rate: float,
        run_benchmark: bool = False,
    ) -> dict[str, Any]:
        try:
            report = run_phase6_provenance_pipeline(
                config=self._config,
                mechanism=mechanism,
                missing_rate=missing_rate,
                run_benchmark=run_benchmark,
            )
        except ProvenanceDataNotReadyError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "PROVENANCE_INPUTS_NOT_READY", "message": str(exc)},
            ) from exc
        except (ProvenanceError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "PROVENANCE_SIMULATION_FAILED", "message": str(exc)},
            ) from exc

        return {
            "status": "completed",
            "message": (
                f"Simulated partial observability scenario '{mechanism}' at "
                f"{int(round(missing_rate * 100))}% missingness."
            ),
            "report": report,
        }

    def get_report(self) -> dict[str, Any]:
        report = load_provenance_report(self._config)
        return {"available": report is not None, "report": report}

    def list_edges(
        self,
        state: str | None = None,
        split: str | None = None,
        timestep: int | None = None,
        tx_id: int | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> dict[str, Any]:
        return query_provenance_edges(
            config=self._config,
            state=state,
            split=split,
            timestep=timestep,
            tx_id=tx_id,
            limit=limit,
            offset=offset,
        )

    def get_edge_detail(self, edge_id: str) -> dict[str, Any]:
        try:
            return get_provenance_edge_detail(config=self._config, edge_id=edge_id)
        except ProvenanceDataNotReadyError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "PROVENANCE_NOT_READY", "message": str(exc)},
            ) from exc
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "PROVENANCE_EDGE_NOT_FOUND", "message": str(exc)},
            ) from exc

    def get_figure_path(self, figure_name: str) -> Path:
        if figure_name not in ALLOWED_PROVENANCE_FIGURES:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "FIGURE_NOT_FOUND", "message": f"Unknown figure '{figure_name}'."},
            )
        fig_path = self._config.figures_dir / figure_name
        if not fig_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "FIGURE_NOT_GENERATED", "message": f"Figure '{figure_name}' not found."},
            )
        return fig_path
