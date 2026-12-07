"""Service layer bridging FastAPI reliability routes with ml_engine.reliability."""

from pathlib import Path
from typing import Any

from fastapi import HTTPException, status

from ml_engine.reliability import (
    Phase7Config,
    ReliabilityDataNotReadyError,
    ReliabilityError,
    get_reliability_status,
    get_transaction_reliability_detail,
    load_phase7_config,
    load_reliability_report,
    query_node_reliability,
    run_phase7_reliability_pipeline,
)

ALLOWED_RELIABILITY_FIGURES = {
    "reliability_vs_risk_scatter.png",
    "reliability_calibration_curve.png",
    "reliability_missingness_comparison.png",
}


class ReliabilityService:
    """Handles Phase 7 evidence reliability assessment, calibration, and region inspection."""

    def __init__(self, config: Phase7Config | None = None) -> None:
        self._config = config or load_phase7_config()

    def get_status(self) -> dict[str, Any]:
        return get_reliability_status(self._config)

    def assess(self, model_key: str = "gat") -> dict[str, Any]:
        try:
            report = run_phase7_reliability_pipeline(
                config=self._config,
                model_key=model_key,
            )
        except ReliabilityDataNotReadyError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "RELIABILITY_INPUTS_NOT_READY", "message": str(exc)},
            ) from exc
        except ReliabilityError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"code": "RELIABILITY_ASSESSMENT_FAILED", "message": str(exc)},
            ) from exc

        return {
            "status": "completed",
            "message": f"Phase 7 evidence reliability assessment completed for '{model_key}'.",
            "report": report,
        }

    def get_report(self) -> dict[str, Any]:
        report = load_reliability_report(self._config)
        return {"available": report is not None, "report": report}

    def list_transactions(
        self,
        tier: str | None = None,
        quadrant: str | None = None,
        split: str | None = None,
        dependent_only: bool = False,
        tx_id: int | None = None,
        sort_by: str = "high_risk_low_reliability",
        limit: int = 25,
        offset: int = 0,
    ) -> dict[str, Any]:
        return query_node_reliability(
            config=self._config,
            tier=tier,
            quadrant=quadrant,
            split=split,
            dependent_only=dependent_only,
            tx_id=tx_id,
            sort_by=sort_by,
            limit=limit,
            offset=offset,
        )

    def get_transaction_detail(self, tx_id: int) -> dict[str, Any]:
        try:
            return get_transaction_reliability_detail(config=self._config, tx_id=tx_id)
        except ReliabilityDataNotReadyError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "RELIABILITY_NOT_READY", "message": str(exc)},
            ) from exc
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "TRANSACTION_NOT_FOUND", "message": str(exc)},
            ) from exc

    def get_figure_path(self, figure_name: str) -> Path:
        if figure_name not in ALLOWED_RELIABILITY_FIGURES:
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
