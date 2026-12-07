"""Service layer bridging FastAPI drift routes with ml_engine.adaptation."""

from pathlib import Path
from typing import Any

from fastapi import HTTPException, status

from ml_engine.adaptation import (
    AdaptationDataNotReadyError,
    AdaptationError,
    Phase10Config,
    get_drift_status,
    load_drift_report,
    load_phase10_config,
    query_cold_start_nodes,
    run_phase10_drift_and_cold_start_pipeline,
)

ALLOWED_DRIFT_FIGURES = {
    "drift_temporal_timeline.png",
    "drift_adaptation_comparison.png",
    "cold_start_tier_comparison.png",
}


class DriftService:
    """Handles Phase 10 temporal drift monitoring, adaptation experiments, and cold-start queries."""

    def __init__(self, config: Phase10Config | None = None) -> None:
        self._config = config or load_phase10_config()

    def get_status(self) -> dict[str, Any]:
        return get_drift_status(self._config)

    def run_analysis(self) -> dict[str, Any]:
        try:
            report = run_phase10_drift_and_cold_start_pipeline(self._config)
        except AdaptationDataNotReadyError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "DRIFT_INPUTS_NOT_READY", "message": str(exc)},
            ) from exc
        except AdaptationError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"code": "DRIFT_ANALYSIS_FAILED", "message": str(exc)},
            ) from exc

        return {
            "status": "completed",
            "message": "Phase 10 temporal drift and cold-start analysis completed.",
            "report": report,
        }

    def get_report(self) -> dict[str, Any]:
        report = load_drift_report(self._config)
        return {"available": report is not None, "report": report}

    def list_cold_start(
        self,
        history_tier: str | None = None,
        assessment_status: str | None = None,
        split: str | None = None,
        tx_id: int | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> dict[str, Any]:
        return query_cold_start_nodes(
            config=self._config,
            history_tier=history_tier,
            assessment_status=assessment_status,
            split=split,
            tx_id=tx_id,
            limit=limit,
            offset=offset,
        )

    def get_figure_path(self, figure_name: str) -> Path:
        if figure_name not in ALLOWED_DRIFT_FIGURES:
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
