"""FastAPI integration tests for Phase 2 temporal graph endpoints."""

from collections.abc import Generator
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd
from sqlalchemy.orm import Session

from app.api.deps import get_db_session, get_graph_service
from app.core.config import Settings
from app.main import create_app
from app.services.graph_service import GraphService
from ml_engine.graph_builder import Phase2Config


def _build_temp_graph_app(
    tmp_path: Path, db_session: Session
) -> tuple[TestClient, Phase2Config]:
    graphs_dir = tmp_path / "processed" / "graphs"
    cfg = Phase2Config(
        processed_dir=tmp_path / "processed",
        graphs_dir=graphs_dir,
        snapshots_dir=graphs_dir / "snapshots",
        splits_dir=graphs_dir / "splits",
        reports_dir=tmp_path / "reports",
        figures_dir=tmp_path / "reports" / "figures",
    )
    service = GraphService(config=cfg)
    app = create_app(Settings(APP_ENV="test", CORS_ORIGINS="http://localhost:5173"))

    def _override_db() -> Generator[Session, None, None]:
        yield db_session

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_graph_service] = lambda: service
    return TestClient(app), cfg


def _seed_phase1_processed(processed_dir: Path) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "tx_id": [10, 11, 12, 13, 14, 15],
            "timestep": [1, 1, 1, 2, 3, 4],
            "split": ["train", "train", "train", "train", "val", "test"],
            "label": ["illicit", "licit", "unknown", "illicit", "licit", "unknown"],
            "is_labeled": [True, True, False, True, True, False],
            "feat_1": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        }
    ).to_csv(processed_dir / "transactions_clean.csv", index=False)
    pd.DataFrame(
        {
            "src_tx_id": [10, 11, 10, 13],
            "dst_tx_id": [11, 12, 13, 14],
        }
    ).to_csv(processed_dir / "edges_clean.csv", index=False)
    (processed_dir / "_phase1_manifest.json").write_text(
        json.dumps({"status": "completed"}), encoding="utf-8"
    )


def test_graph_endpoints_before_and_after_build(
    tmp_path: Path, test_db_session: Session
) -> None:
    client, cfg = _build_temp_graph_app(tmp_path, test_db_session)
    with client:
        status_before = client.get("/api/v1/graph/status")
        assert status_before.status_code == 200
        assert status_before.json()["graph_ready"] is False

        fail_build = client.post("/api/v1/graph/build")
        assert fail_build.status_code == 400
        assert fail_build.json()["error"]["code"] == "GRAPH_BUILD_FAILED"

        _seed_phase1_processed(cfg.processed_dir)
        ok_build = client.post("/api/v1/graph/build")
        assert ok_build.status_code == 200
        assert ok_build.json()["snapshot_count"] == 4

        stats_resp = client.get("/api/v1/graph/statistics")
        assert stats_resp.status_code == 200
        assert stats_resp.json()["available"] is True
        assert stats_resp.json()["statistics"]["global_statistics"]["node_count"] == 6

        nbr_resp = client.get("/api/v1/graph/neighborhood/10?hops=1&max_timestep=1")
        assert nbr_resp.status_code == 200
        nbr_data = nbr_resp.json()
        assert all(n["timestep"] <= 1 for n in nbr_data["nodes"])
        assert {n["tx_id"] for n in nbr_data["nodes"]} == {10, 11}

        snap_resp = client.get("/api/v1/graph/snapshots/1")
        assert snap_resp.status_code == 200
        assert snap_resp.json()["timestep"] == 1

        fig_resp = client.get("/api/v1/graph/figures/graph_temporal_growth.png")
        assert fig_resp.status_code == 200
        assert fig_resp.headers["content-type"] == "image/png"
