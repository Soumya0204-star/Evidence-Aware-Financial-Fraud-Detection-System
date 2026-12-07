"""GNN training, evaluation, fraud prediction, and neighborhood explanation API routes."""

from typing import Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse

from app.api.deps import get_gnn_service
from app.schemas.gnn import (
    GNNEvaluationResponse,
    GNNPredictionsListResponse,
    GNNStatusResponse,
    GNNTrainResponse,
    NeighborhoodExplanationResponse,
    TransactionPredictionRequest,
    TransactionPredictionResponse,
)
from app.services.gnn_service import GNNService

router = APIRouter(tags=["GNN Fraud Detection & Predictions"])


@router.get(
    "/models/gnn/status",
    response_model=GNNStatusResponse,
    summary="Check Phase 4 GraphSAGE & GAT training readiness",
)
def read_gnn_status(
    service: GNNService = Depends(get_gnn_service),
) -> GNNStatusResponse:
    return GNNStatusResponse(**service.get_status())


@router.post(
    "/models/gnn/train",
    response_model=GNNTrainResponse,
    summary="Train and tune GraphSAGE and GAT on chronological PyG splits",
)
def train_gnns(
    service: GNNService = Depends(get_gnn_service),
) -> GNNTrainResponse:
    return GNNTrainResponse(**service.train_and_evaluate())


@router.get(
    "/models/gnn/evaluation",
    response_model=GNNEvaluationResponse,
    summary="Retrieve GNN evaluation metrics, PR curves, and comparison vs. baselines",
)
def read_gnn_evaluation(
    service: GNNService = Depends(get_gnn_service),
) -> GNNEvaluationResponse:
    return GNNEvaluationResponse(**service.get_evaluation())


@router.get(
    "/models/gnn/predictions",
    response_model=GNNPredictionsListResponse,
    summary="Inspect GNN transaction fraud predictions across chronological splits",
)
def read_gnn_predictions(
    model_key: Literal["graphsage", "gat"] = Query(default="gat"),
    split: Literal["train", "val", "test"] | None = Query(default="test"),
    true_label: Literal["illicit", "licit", "unknown"] | None = Query(default=None),
    predicted_label: Literal["illicit", "licit"] | None = Query(default=None),
    tx_id: int | None = Query(default=None),
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    service: GNNService = Depends(get_gnn_service),
) -> GNNPredictionsListResponse:
    return GNNPredictionsListResponse(
        **service.get_predictions(
            model_key=model_key,
            split=split,
            true_label=true_label,
            predicted_label=predicted_label,
            tx_id=tx_id,
            limit=limit,
            offset=offset,
        )
    )


@router.get(
    "/models/gnn/figures/{figure_name}",
    summary="Serve generated Phase 4 GNN evaluation PNG plots",
)
def read_gnn_figure(
    figure_name: str,
    service: GNNService = Depends(get_gnn_service),
) -> FileResponse:
    return FileResponse(path=service.get_figure_path(figure_name), media_type="image/png")


@router.post(
    "/predictions/transaction",
    response_model=TransactionPredictionResponse,
    summary="Score a transaction with GNNs & baselines (reliability reported separately)",
)
def predict_transaction(
    payload: TransactionPredictionRequest,
    service: GNNService = Depends(get_gnn_service),
) -> TransactionPredictionResponse:
    return TransactionPredictionResponse(**service.predict_transaction(tx_id=payload.tx_id))


@router.get(
    "/predictions/transaction/{tx_id}/explanation",
    response_model=NeighborhoodExplanationResponse,
    summary="Return local neighborhood with GAT attention or GraphSAGE gradient influence",
)
def explain_transaction(
    tx_id: int,
    model_key: Literal["graphsage", "gat"] = Query(default="gat"),
    hops: int = Query(default=2, ge=1, le=2),
    max_nodes: int = Query(default=50, ge=10, le=120),
    service: GNNService = Depends(get_gnn_service),
) -> NeighborhoodExplanationResponse:
    return NeighborhoodExplanationResponse(
        **service.explain_neighborhood(
            tx_id=tx_id,
            model_key=model_key,
            hops=hops,
            max_nodes=max_nodes,
        )
    )
