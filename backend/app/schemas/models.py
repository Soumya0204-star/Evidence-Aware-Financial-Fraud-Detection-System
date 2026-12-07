"""Pydantic schemas for Phase 3 baseline training, evaluation, and predictions."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class BaselineStatusResponse(BaseModel):
    phase1_ready: bool
    baselines_ready: bool
    trained_at: str | None = None
    models: list[str] = Field(default_factory=list)
    artifacts: dict[str, str | None]


class BaselineTrainResponse(BaseModel):
    status: str
    message: str
    report: dict[str, Any]


class BaselineEvaluationResponse(BaseModel):
    available: bool
    report: dict[str, Any] | None = None


class BaselinePredictionRowSchema(BaseModel):
    tx_id: int
    timestep: int
    split: str
    true_label: str
    is_labeled: bool
    fraud_probability: float
    predicted_label: Literal["illicit", "licit"]


class BaselinePredictionsListResponse(BaseModel):
    available: bool
    model_key: str
    total_matching: int
    limit: int
    offset: int
    items: list[BaselinePredictionRowSchema]


class SinglePredictionRequest(BaseModel):
    tx_id: int = Field(..., ge=1, description="Transaction ID to score with saved baselines")


class ModelScoreSchema(BaseModel):
    model_key: str
    display_name: str
    fraud_probability: float
    threshold: float
    predicted_label: Literal["illicit", "licit"]


class SinglePredictionResponse(BaseModel):
    tx_id: int
    timestep: int
    split: str
    true_label: str
    is_labeled: bool
    predictions: list[ModelScoreSchema]
