"""Service layer bridging FastAPI GNN prediction routes with ml_engine.models."""

from pathlib import Path
from typing import Any

from fastapi import HTTPException, status

from ml_engine.models import (
    GNNDataNotReadyError,
    GNNNotTrainedError,
    Phase3Config,
    Phase4Config,
    explain_transaction_neighborhood,
    get_gnn_status,
    load_gnn_evaluation,
    load_phase3_config,
    load_phase4_config,
    predict_transaction_gnn_and_baselines,
    query_gnn_predictions,
    run_phase4_gnn_pipeline,
)

ALLOWED_GNN_FIGURES = {
    "gnn_pr_curves.png",
    "gnn_confusion_matrices.png",
    "gnn_vs_baselines_comparison.png",
}


class GNNService:
    """Coordinates Phase 4 GraphSAGE/GAT training, evaluation, and predictions."""

    def __init__(
        self,
        config: Phase4Config | None = None,
        baseline_config: Phase3Config | None = None,
    ) -> None:
        self._config = config or load_phase4_config()
        self._baseline_config = baseline_config or load_phase3_config()

    def get_status(self) -> dict[str, Any]:
        return get_gnn_status(self._config)

    def train_and_evaluate(self) -> dict[str, Any]:
        try:
            report = run_phase4_gnn_pipeline(
                config=self._config,
                baseline_config=self._baseline_config,
            )
        except GNNDataNotReadyError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "PHASE2_GRAPHS_NOT_READY", "message": str(exc)},
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"code": "GNN_TRAINING_FAILED", "message": str(exc)},
            ) from exc

        return {
            "status": "completed",
            "message": "Phase 4 GraphSAGE and GAT trained, tuned (val-only), and evaluated.",
            "report": report,
        }

    def get_evaluation(self) -> dict[str, Any]:
        report = load_gnn_evaluation(self._config)
        return {"available": report is not None, "report": report}

    def get_predictions(
        self,
        model_key: str = "gat",
        split: str | None = "test",
        true_label: str | None = None,
        predicted_label: str | None = None,
        tx_id: int | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> dict[str, Any]:
        try:
            return query_gnn_predictions(
                config=self._config,
                model_key=model_key,
                split=split,
                true_label=true_label,
                predicted_label=predicted_label,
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
            return predict_transaction_gnn_and_baselines(
                config=self._config,
                tx_id=tx_id,
                baseline_config=self._baseline_config,
            )
        except GNNNotTrainedError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "GNN_NOT_TRAINED", "message": str(exc)},
            ) from exc
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "TRANSACTION_NOT_FOUND", "message": str(exc)},
            ) from exc

    def explain_neighborhood(
        self,
        tx_id: int,
        model_key: str = "gat",
        hops: int = 2,
        max_nodes: int = 60,
    ) -> dict[str, Any]:
        try:
            return explain_transaction_neighborhood(
                config=self._config,
                tx_id=tx_id,
                model_key=model_key,
                hops=hops,
                max_nodes=max_nodes,
            )
        except GNNNotTrainedError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "GNN_NOT_TRAINED", "message": str(exc)},
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={"code": "INVALID_MODEL_KEY", "message": str(exc)},
            ) from exc
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "TRANSACTION_NOT_FOUND", "message": str(exc)},
            ) from exc

    def get_figure_path(self, figure_name: str) -> Path:
        if figure_name not in ALLOWED_GNN_FIGURES:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "FIGURE_NOT_FOUND", "message": f"Unknown figure '{figure_name}'."},
            )
        path = self._config.figures_dir / figure_name
        if not path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "FIGURE_NOT_GENERATED", "message": "GNN figure not generated yet."},
            )
        return path
