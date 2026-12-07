"""Baseline model training, evaluation, and prediction API routes."""

from typing import Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse

from app.api.deps import get_baseline_model_service
from app.schemas.models import (
    BaselineEvaluationResponse,
    BaselinePredictionsListResponse,
    BaselineStatusResponse,
    BaselineTrainResponse,
    SinglePredictionRequest,
    SinglePredictionResponse,
)
from app.services.model_service import BaselineModelService

router = APIRouter(prefix="/models/baselines", tags=["Baseline Models & Evaluation"])


@router.get(
    "/status",
    response_model=BaselineStatusResponse,
    summary="Check Phase 3 baseline training readiness and artifact paths",
)
def read_baseline_status(
    service: BaselineModelService = Depends(get_baseline_model_service),
) -> BaselineStatusResponse:
    return BaselineStatusResponse(**service.get_status())


@router.post(
    "/train",
    response_model=BaselineTrainResponse,
    summary="Train and tune Logistic Regression, Random Forest, and XGBoost baselines",
)
def train_baselines(
    service: BaselineModelService = Depends(get_baseline_model_service),
) -> BaselineTrainResponse:
    return BaselineTrainResponse(**service.train_and_evaluate())


@router.get(
    "/evaluation",
    response_model=BaselineEvaluationResponse,
    summary="Retrieve held-out test metrics, confusion matrices, PR curves, and resource usage",
)
def read_baseline_evaluation(
    service: BaselineModelService = Depends(get_baseline_model_service),
) -> BaselineEvaluationResponse:
    return BaselineEvaluationResponse(**service.get_evaluation())


@router.get(
    "/predictions",
    response_model=BaselinePredictionsListResponse,
    summary="Inspect saved held-out test predictions across baseline models",
)
def read_baseline_predictions(
    model_key: Literal["logistic_regression", "random_forest", "xgboost"] = Query(
        default="xgboost"
    ),
    true_label: Literal["illicit", "licit", "unknown"] | None = Query(default=None),
    predicted_label: Literal["illicit", "licit"] | None = Query(default=None),
    is_labeled: bool | None = Query(default=None),
    tx_id: int | None = Query(default=None),
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    service: BaselineModelService = Depends(get_baseline_model_service),
) -> BaselinePredictionsListResponse:
    return BaselinePredictionsListResponse(
        **service.get_predictions(
            model_key=model_key,
            true_label=true_label,
            predicted_label=predicted_label,
            is_labeled=is_labeled,
            tx_id=tx_id,
            limit=limit,
            offset=offset,
        )
    )


@router.post(
    "/predict",
    response_model=SinglePredictionResponse,
    summary="Score a transaction across all three saved baseline models",
)
def predict_with_baselines(
    payload: SinglePredictionRequest,
    service: BaselineModelService = Depends(get_baseline_model_service),
) -> SinglePredictionResponse:
    return SinglePredictionResponse(**service.predict_transaction(tx_id=payload.tx_id))


@router.get(
    "/figures/{figure_name}",
    summary="Serve generated Phase 3 baseline evaluation PNG plots",
)
def read_baseline_figure(
    figure_name: str,
    service: BaselineModelService = Depends(get_baseline_model_service),
) -> FileResponse:
    return FileResponse(path=service.get_figure_path(figure_name), media_type="image/png")
