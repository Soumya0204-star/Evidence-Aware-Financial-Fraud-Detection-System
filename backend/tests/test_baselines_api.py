"""FastAPI integration tests for Phase 3 baseline training, evaluation, and predictions."""

from collections.abc import Generator
import json
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.api.deps import get_baseline_model_service, get_db_session
from app.core.config import Settings
from app.main import create_app
from app.services.model_service import BaselineModelService
from ml_engine.models import Phase3Config


def _build_temp_baselines_app(
    tmp_path: Path, db_session: Session
) -> tuple[TestClient, Phase3Config]:
    cfg = Phase3Config(
        processed_dir=tmp_path / "processed",
        baselines_dir=tmp_path / "processed" / "models" / "baselines",
        reports_dir=tmp_path / "reports",
        figures_dir=tmp_path / "reports" / "figures",
        seed=42,
        lr_c_grid=[0.5],
        lr_max_iter=200,
        rf_grid=[{"n_estimators": 15, "max_depth": 4, "min_samples_leaf": 1}],
        xgb_grid=[
            {
                "n_estimators": 15,
                "max_depth": 3,
                "learning_rate": 0.1,
                "subsample": 1.0,
                "colsample_bytree": 1.0,
            }
        ],
    )
    service = BaselineModelService(config=cfg)
    app = create_app(Settings(APP_ENV="test", CORS_ORIGINS="http://localhost:5173"))

    def _override_db() -> Generator[Session, None, None]:
        yield db_session

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_baseline_model_service] = lambda: service
    return TestClient(app), cfg


def _seed_processed_txs(processed_dir: Path) -> int:
    processed_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    rows = []
    tx_id = 1000
    for split, t_step in (("train", 1), ("val", 2), ("test", 3)):
        for i in range(30):
            tx_id += 1
            if i % 5 == 0:
                lbl, is_lbl, feats = "unknown", False, rng.normal(0.0, 1.0, 4)
            elif i % 5 == 1:
                lbl, is_lbl, feats = "illicit", True, rng.normal(2.0, 0.7, 4)
            else:
                lbl, is_lbl, feats = "licit", True, rng.normal(-1.0, 0.7, 4)
            rows.append(
                {
                    "tx_id": tx_id,
                    "timestep": t_step,
                    "split": split,
                    "label": lbl,
                    "is_labeled": is_lbl,
                    "feat_1": float(feats[0]),
                    "feat_2": float(feats[1]),
                    "feat_3": float(feats[2]),
                    "feat_4": float(feats[3]),
                }
            )
    pd.DataFrame(rows).to_csv(processed_dir / "transactions_clean.csv", index=False)
    (processed_dir / "_phase1_manifest.json").write_text(
        json.dumps({"status": "completed"}), encoding="utf-8"
    )
    return tx_id


def test_baseline_api_train_eval_predictions_and_predict(
    tmp_path: Path, test_db_session: Session
) -> None:
    client, cfg = _build_temp_baselines_app(tmp_path, test_db_session)
    with client:
        st0 = client.get("/api/v1/models/baselines/status")
        assert st0.status_code == 200
        assert st0.json()["baselines_ready"] is False

        fail_train = client.post("/api/v1/models/baselines/train")
        assert fail_train.status_code == 400

        last_tx_id = _seed_processed_txs(cfg.processed_dir)
        ok_train = client.post("/api/v1/models/baselines/train")
        assert ok_train.status_code == 200
        assert ok_train.json()["status"] == "completed"

        eval_resp = client.get("/api/v1/models/baselines/evaluation")
        assert eval_resp.status_code == 200
        eval_data = eval_resp.json()
        assert eval_data["available"] is True
        assert len(eval_data["report"]["models"]) == 3

        preds_resp = client.get(
            "/api/v1/models/baselines/predictions?model_key=xgboost&limit=10"
        )
        assert preds_resp.status_code == 200
        assert preds_resp.json()["available"] is True
        assert preds_resp.json()["total_matching"] == 30

        score_resp = client.post(
            "/api/v1/models/baselines/predict", json={"tx_id": last_tx_id}
        )
        assert score_resp.status_code == 200
        assert len(score_resp.json()["predictions"]) == 3

        fig_resp = client.get("/api/v1/models/baselines/figures/baseline_pr_curves.png")
        assert fig_resp.status_code == 200
        assert fig_resp.headers["content-type"] == "image/png"
