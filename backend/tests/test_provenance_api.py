"""FastAPI integration tests for Phase 6 provenance and partial observability routes."""

from collections.abc import Generator
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.api.deps import get_db_session, get_provenance_service
from app.core.config import Settings
from app.main import create_app
from app.services.provenance_service import ProvenanceService
from ml_engine.tests.test_provenance import seed_synthetic_phase6_workspace


def test_provenance_api_simulate_report_edges_and_detail(
    tmp_path: Path, test_db_session: Session
) -> None:
    cfg = seed_synthetic_phase6_workspace(tmp_path)
    service = ProvenanceService(config=cfg)
    app = create_app(Settings(APP_ENV="test", CORS_ORIGINS="http://localhost:5173"))

    def _override_db() -> Generator[Session, None, None]:
        yield test_db_session

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_provenance_service] = lambda: service

    with TestClient(app) as client:
        st0 = client.get("/api/v1/provenance/status")
        assert st0.status_code == 200
        assert st0.json()["phase2_ready"] is True
        assert st0.json()["provenance_ready"] is False
        assert st0.json()["disclosure"]["is_simulated"] is True

        sim_resp = client.post(
            "/api/v1/provenance/simulate",
            json={
                "mechanism": "temporal_delay",
                "missing_rate": 0.20,
                "run_benchmark": True,
            },
        )
        assert sim_resp.status_code == 200
        assert sim_resp.json()["status"] == "completed"

        rep_resp = client.get("/api/v1/provenance/report")
        assert rep_resp.status_code == 200
        assert rep_resp.json()["available"] is True
        assert rep_resp.json()["report"]["active_scenario"]["mechanism"] == "temporal_delay"

        edges_resp = client.get("/api/v1/provenance/edges?state=delayed&limit=10")
        assert edges_resp.status_code == 200
        edges_data = edges_resp.json()
        assert edges_data["available"] is True
        assert edges_data["total_matching"] > 0
        edge_id = edges_data["items"][0]["edge_id"]
        assert edges_data["items"][0]["provenance_state"] == "delayed"
        assert edges_data["items"][0]["in_observed_graph"] is False

        detail_resp = client.get(f"/api/v1/provenance/edges/{edge_id}")
        assert detail_resp.status_code == 200
        assert detail_resp.json()["edge_id"] == edge_id
        assert detail_resp.json()["is_simulated"] is True

        fig_resp = client.get(
            "/api/v1/provenance/figures/provenance_performance_degradation.png"
        )
        assert fig_resp.status_code == 200
        assert fig_resp.headers["content-type"] == "image/png"
