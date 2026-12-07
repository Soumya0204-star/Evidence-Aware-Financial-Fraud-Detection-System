"""Service layer bridging FastAPI baseline routes with ml_engine.models."""

from pathlib import Path
from typing import Any

from fastapi import HTTPException, status

from ml_engine.models import (
    BaselineDataNotReadyError,
    BaselineNotTrainedError,
    Phase3Config,
    get_baseline_status,
    load_baseline_evaluation,
    load_phase3_config,
    predict_transaction_with_baselines,
    query_baseline_predictions,
    run_phase3_baseline_pipeline,
)

ALLOWED_BASELINE_FIGURES = {
    "baseline_pr_curves.png",
    "baseline_confusion_matrices.png",
    "baseline_model_comparison.png",
}


class BaselineModelService:
    """Coordinates Phase 3 conventional ML training, evaluation, and predictions."""

    def __init__(self, config: Phase3Config | None = None) -> None:
        self._config = config or load_phase3_config()

    def get_status(self) -> dict[str, Any]:
        return get_baseline_status(self._config)

    def train_and_evaluate(self) -> dict[str, Any]:
        try:
            report = run_phase3_baseline_pipeline(self._config)
        except BaselineDataNotReadyError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "PHASE1_DATA_NOT_READY", "message": str(exc)},
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"code": "BASELINE_TRAINING_FAILED", "message": str(exc)},
            ) from exc

        return {
            "status": "completed",
            "message": "Phase 3 conventional ML baselines trained, tuned (val-only), and evaluated.",
            "report": report,
        }

    def get_evaluation(self) -> dict[str, Any]:
        report = load_baseline_evaluation(self._config)
        return {"available": report is not None, "report": report}

    def get_predictions(
        self,
        model_key: str = "xgboost",
        true_label: str | None = None,
        predicted_label: str | None = None,
        is_labeled: bool | None = None,
        tx_id: int | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> dict[str, Any]:
        try:
            return query_baseline_predictions(
                config=self._config,
                model_key=model_key,
                true_label=true_label,
                predicted_label=predicted_label,
                is_labeled=is_labeled,
                tx_id=tx_id,
                limit=limit,
                offset=offset,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={"code": "INVALID_MODEL_KEY", "message": str(exc)},
            ) from exc

    def predict_transaction(self, tx_id: int) -> dict[str, Any]:
        try:
            return predict_transaction_with_baselines(config=self._config, tx_id=tx_id)
        except BaselineNotTrainedError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "BASELINES_NOT_TRAINED", "message": str(exc)},
            ) from exc
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "TRANSACTION_NOT_FOUND", "message": str(exc)},
            ) from exc

    def get_figure_path(self, figure_name: str) -> Path:
        if figure_name not in ALLOWED_BASELINE_FIGURES:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "FIGURE_NOT_FOUND", "message": f"Unknown figure '{figure_name}'."},
            )
        path = self._config.figures_dir / figure_name
        if not path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "FIGURE_NOT_GENERATED", "message": "Baseline figure not generated yet."},
            )
        return path
