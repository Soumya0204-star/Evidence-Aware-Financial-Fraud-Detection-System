"""Service layer bridging FastAPI group endpoints with ml_engine.group_analysis."""

from pathlib import Path
from typing import Any

from fastapi import HTTPException, status

from ml_engine.group_analysis import (
    GroupAnalysisError,
    GroupDataNotReadyError,
    Phase5Config,
    get_group_detail,
    get_groups_status,
    list_groups,
    load_group_report,
    load_phase5_config,
    run_phase5_group_pipeline,
)

ALLOWED_GROUP_FIGURES = {
    "group_risk_distribution.png",
    "group_vs_tx_comparison.png",
    "top_suspicious_group_subgraph.png",
}


class GroupAnalysisService:
    """Handles Phase 5 suspicious group extraction, reporting, and subgraph lookup."""

    def __init__(self, config: Phase5Config | None = None) -> None:
        self._config = config or load_phase5_config()

    def get_status(self) -> dict[str, Any]:
        return get_groups_status(self._config)

    def run_analysis(self) -> dict[str, Any]:
        try:
            report = run_phase5_group_pipeline(self._config)
        except GroupDataNotReadyError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "GROUP_INPUTS_NOT_READY", "message": str(exc)},
            ) from exc
        except GroupAnalysisError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"code": "GROUP_ANALYSIS_FAILED", "message": str(exc)},
            ) from exc

        return {
            "status": "completed",
            "message": "Phase 5 suspicious group extraction and evaluation completed.",
            "report": report,
        }

    def get_report(self) -> dict[str, Any]:
        report = load_group_report(self._config)
        return {"available": report is not None, "report": report}

    def list_groups(
        self,
        group_type: str = "suspicious",
        split: str | None = None,
        risk_tier: str | None = None,
        min_size: int | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> dict[str, Any]:
        return list_groups(
            config=self._config,
            group_type=group_type,
            split=split,
            risk_tier=risk_tier,
            min_size=min_size,
            limit=limit,
            offset=offset,
        )

    def get_detail(self, group_id: str) -> dict[str, Any]:
        try:
            return get_group_detail(config=self._config, group_id=group_id)
        except GroupAnalysisError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "GROUPS_NOT_ANALYZED", "message": str(exc)},
            ) from exc
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "GROUP_NOT_FOUND", "message": str(exc)},
            ) from exc

    def get_figure_path(self, figure_name: str) -> Path:
        if figure_name not in ALLOWED_GROUP_FIGURES:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "FIGURE_NOT_FOUND", "message": f"Unknown figure '{figure_name}'."},
            )
        path = self._config.figures_dir / figure_name
        if not path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "FIGURE_NOT_GENERATED", "message": "Group figure not generated yet."},
            )
        return path
