"""FastAPI integration tests for Phase 1 dataset ingestion, audit, and transaction routes."""

from collections.abc import Generator
import csv
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.api.deps import get_dataset_service, get_db_session
from app.core.config import Settings
from app.main import create_app
from app.services.dataset_service import DatasetService
from ml_engine.data_ingestion import Phase1Config


def _build_temp_dataset_app(tmp_path: Path, db_session: Session) -> tuple[TestClient, Phase1Config]:
    cfg = Phase1Config(
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        reports_dir=tmp_path / "reports",
        figures_dir=tmp_path / "reports" / "figures",
        elliptic_filenames={
            "features": "elliptic_txs_features.csv",
            "classes": "elliptic_txs_classes.csv",
            "edgelist": "elliptic_txs_edgelist.csv",
        },
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        unknown_codes={"unknown", "3", "-1"},
        illicit_codes={"1", "illicit"},
        licit_codes={"2", "licit"},
    )
    service = DatasetService(config=cfg)
    settings = Settings(APP_ENV="test", CORS_ORIGINS="http://localhost:5173")
    app = create_app(custom_settings=settings)

    def _override_db() -> Generator[Session, None, None]:
        yield db_session

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_dataset_service] = lambda: service
    return TestClient(app), cfg


def _populate_synthetic_csvs(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    with (raw_dir / "elliptic_txs_features.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for idx, ts in enumerate([1, 1, 2, 3, 4, 5], start=1):
            writer.writerow([1000 + idx, ts, float(idx), float(idx * 2), float(idx * 3)])

    with (raw_dir / "elliptic_txs_classes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["txId", "class"])
        writer.writerows(
            [
                [1001, "1"],
                [1002, "2"],
                [1003, "unknown"],
                [1004, "2"],
                [1005, "1"],
                [1006, "unknown"],
            ]
        )

    with (raw_dir / "elliptic_txs_edgelist.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["txId1", "txId2"])
        writer.writerows([[1001, 1002], [1003, 1004], [1005, 1006]])


def test_dataset_status_and_ingest_when_missing(tmp_path: Path, test_db_session: Session) -> None:
    client, _ = _build_temp_dataset_app(tmp_path, test_db_session)
    with client:
        status_resp = client.get("/api/v1/datasets/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["raw_files"]["all_present"] is False

        ingest_resp = client.post("/api/v1/datasets/ingest")
        assert ingest_resp.status_code == 404
        assert ingest_resp.json()["error"]["code"] == "RAW_DATASET_NOT_FOUND"

        tx_resp = client.get("/api/v1/transactions")
        assert tx_resp.status_code == 200
        assert tx_resp.json()["available"] is False


def test_dataset_ingest_audit_dictionary_figures_and_search(
    tmp_path: Path, test_db_session: Session
) -> None:
    client, cfg = _build_temp_dataset_app(tmp_path, test_db_session)
    _populate_synthetic_csvs(cfg.raw_dir)

    with client:
        ingest_resp = client.post("/api/v1/datasets/ingest")
        assert ingest_resp.status_code == 200
        ingest_data = ingest_resp.json()
        assert ingest_data["status"] == "completed"
        assert ingest_data["audit"]["summary_metrics"]["clean_transactions"] == 6

        audit_resp = client.get("/api/v1/datasets/audit")
        assert audit_resp.status_code == 200
        assert audit_resp.json()["available"] is True
        assert audit_resp.json()["audit"]["summary_metrics"]["unknown_count"] == 2

        dict_resp = client.get("/api/v1/datasets/dictionary")
        assert dict_resp.status_code == 200
        assert dict_resp.json()["available"] is True

        fig_resp = client.get("/api/v1/datasets/figures/class_distribution.png")
        assert fig_resp.status_code == 200
        assert fig_resp.headers["content-type"] == "image/png"

        bad_fig_resp = client.get("/api/v1/datasets/figures/secret.png")
        assert bad_fig_resp.status_code == 404

        tx_resp = client.get("/api/v1/transactions?label=unknown")
        assert tx_resp.status_code == 200
        tx_data = tx_resp.json()
        assert tx_data["available"] is True
        assert tx_data["total_matching"] == 2
        assert all(item["label"] == "unknown" and item["is_labeled"] is False for item in tx_data["items"])
