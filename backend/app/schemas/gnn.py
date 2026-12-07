"""Pydantic schemas for Phase 4 GNN models, predictions, and neighborhood explanations."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class GNNStatusResponse(BaseModel):
    phase2_ready: bool
    gnn_ready: bool
    trained_at: str | None = None
    models: list[str] = Field(default_factory=list)
    artifacts: dict[str, str | None]


class GNNTrainResponse(BaseModel):
    status: str
    message: str
    report: dict[str, Any]


class GNNEvaluationResponse(BaseModel):
    available: bool
    report: dict[str, Any] | None = None


class ReliabilityPlaceholderSchema(BaseModel):
    status: Literal["not_assessed"] = "not_assessed"
    reliability_score: float | None = None
    is_reliability_computed: bool = False
    note: str


class GNNPredictionRowSchema(BaseModel):
    tx_id: int
    timestep: int
    split: str
    true_label: str
    is_labeled: bool
    fraud_probability: float
    predicted_label: Literal["illicit", "licit"]
    evidence_reliability: dict[str, Any]


class GNNPredictionsListResponse(BaseModel):
    available: bool
    model_key: str
    total_matching: int
    limit: int
    offset: int
    items: list[GNNPredictionRowSchema]


class TransactionPredictionRequest(BaseModel):
    tx_id: int = Field(..., ge=1, description="Transaction ID to score with GNNs & baselines")


class UnifiedModelScoreSchema(BaseModel):
    model_key: str
    display_name: str
    family: str
    fraud_probability: float
    threshold: float
    predicted_label: Literal["illicit", "licit"]


class TransactionPredictionResponse(BaseModel):
    tx_id: int
    timestep: int
    split: str
    true_label: str
    is_labeled: bool
    gnn_predictions: list[UnifiedModelScoreSchema]
    baseline_predictions: list[UnifiedModelScoreSchema]
    evidence_reliability: ReliabilityPlaceholderSchema


class ExplanationNodeSchema(BaseModel):
    tx_id: int
    timestep: int
    label: str
    fraud_probability: float
    importance_score: float
    is_center: bool


class ExplanationEdgeSchema(BaseModel):
    id: str
    source: int
    target: int
    importance_weight: float
    weight_type: str


class NeighborhoodExplanationResponse(BaseModel):
    tx_id: int
    model_key: str
    display_name: str
    explanation_method: str
    fraud_probability: float
    threshold: float
    predicted_label: Literal["illicit", "licit"]
    true_label: str
    evidence_reliability: dict[str, Any]
    nodes: list[ExplanationNodeSchema]
    edges: list[ExplanationEdgeSchema]
    top_contributing_neighbors: list[ExplanationNodeSchema]
