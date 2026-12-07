"""FastAPI integration tests for Phase 4 GNN endpoints and explanations."""

from collections.abc import Generator
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.api.deps import get_db_session, get_gnn_service
from app.core.config import Settings
from app.main import create_app
from app.services.gnn_service import GNNService
from ml_engine.models import Phase3Config, Phase4Config
from ml_engine.tests.test_gnn import _build_synthetic_split_graphs


def _build_temp_gnn_app(
    tmp_path: Path, db_session: Session
) -> tuple[TestClient, Phase4Config]:
    cfg = Phase4Config(
        processed_dir=tmp_path / "processed",
        graphs_splits_dir=tmp_path / "processed" / "graphs" / "splits",
        gnn_dir=tmp_path / "processed" / "models" / "gnn",
        reports_dir=tmp_path / "reports",
        figures_dir=tmp_path / "reports" / "figures",
        seed=42,
        bidirectional_message_passing=True,
        max_epochs=10,
        patience=4,
        sage_grid=[{"hidden_channels": 16, "dropout": 0.2, "lr": 0.01, "weight_decay": 1e-4}],
        gat_grid=[{"hidden_per_head": 8, "heads": 2, "dropout": 0.2, "attn_dropout": 0.1, "lr": 0.01, "weight_decay": 1e-4}],
    )
    base_cfg = Phase3Config(
        processed_dir=tmp_path / "processed",
        baselines_dir=tmp_path / "processed" / "models" / "baselines",
        reports_dir=tmp_path / "reports",
        figures_dir=tmp_path / "reports" / "figures",
        seed=42,
        lr_c_grid=[0.5],
        lr_max_iter=100,
        rf_grid=[],
        xgb_grid=[],
    )
    service = GNNService(config=cfg, baseline_config=base_cfg)
    app = create_app(Settings(APP_ENV="test", CORS_ORIGINS="http://localhost:5173"))

    def _override_db() -> Generator[Session, None, None]:
        yield db_session

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_gnn_service] = lambda: service
    return TestClient(app), cfg


def test_gnn_api_train_eval_predict_and_explain(
    tmp_path: Path, test_db_session: Session
) -> None:
    client, cfg = _build_temp_gnn_app(tmp_path, test_db_session)
    with client:
        st0 = client.get("/api/v1/models/gnn/status")
        assert st0.status_code == 200
        assert st0.json()["gnn_ready"] is False

        fail_train = client.post("/api/v1/models/gnn/train")
        assert fail_train.status_code == 400

        _build_synthetic_split_graphs(cfg.graphs_splits_dir)
        ok_train = client.post("/api/v1/models/gnn/train")
        assert ok_train.status_code == 200
        assert ok_train.json()["status"] == "completed"

        eval_resp = client.get("/api/v1/models/gnn/evaluation")
        assert eval_resp.status_code == 200
        assert eval_resp.json()["available"] is True
        assert len(eval_resp.json()["report"]["models"]) == 2

        preds_resp = client.get("/api/v1/models/gnn/predictions?model_key=gat&split=test&limit=10")
        assert preds_resp.status_code == 200
        assert preds_resp.json()["available"] is True
        assert preds_resp.json()["total_matching"] == 15

        tx_pred = client.post("/api/v1/predictions/transaction", json={"tx_id": 1047})
        assert tx_pred.status_code == 200
        tx_data = tx_pred.json()
        assert len(tx_data["gnn_predictions"]) == 2
        assert tx_data["evidence_reliability"]["is_reliability_computed"] is False

        exp_resp = client.get("/api/v1/predictions/transaction/1047/explanation?model_key=gat")
        assert exp_resp.status_code == 200
        assert exp_resp.json()["tx_id"] == 1047
        assert len(exp_resp.json()["nodes"]) >= 2

        fig_resp = client.get("/api/v1/models/gnn/figures/gnn_pr_curves.png")
        assert fig_resp.status_code == 200
        assert fig_resp.headers["content-type"] == "image/png"
