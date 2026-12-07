"""FastAPI integration tests for Phase 7 evidence reliability routes."""

from collections.abc import Generator
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.api.deps import get_db_session, get_reliability_service
from app.core.config import Settings
from app.main import create_app
from app.services.reliability_service import ReliabilityService
from ml_engine.tests.test_reliability import seed_synthetic_phase7_workspace


def test_reliability_api_assess_report_list_and_detail(
    tmp_path: Path, test_db_session: Session
) -> None:
    cfg = seed_synthetic_phase7_workspace(tmp_path)
    service = ReliabilityService(config=cfg)
    app = create_app(Settings(APP_ENV="test", CORS_ORIGINS="http://localhost:5173"))

    def _override_db() -> Generator[Session, None, None]:
        yield test_db_session

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_reliability_service] = lambda: service

    with TestClient(app) as client:
        st0 = client.get("/api/v1/reliability/status")
        assert st0.status_code == 200
        assert st0.json()["inputs_ready"] is True
        assert st0.json()["reliability_ready"] is False

        assess_resp = client.post("/api/v1/reliability/assess", json={"model_key": "gat"})
        assert assess_resp.status_code == 200
        assert assess_resp.json()["status"] == "completed"

        rep_resp = client.get("/api/v1/reliability/report")
        assert rep_resp.status_code == 200
        assert rep_resp.json()["available"] is True
        assert "mathematical_definitions" in rep_resp.json()["report"]

        list_resp = client.get("/api/v1/reliability/transactions?dependent_only=true&limit=10")
        assert list_resp.status_code == 200
        data = list_resp.json()
        assert data["available"] is True
        assert data["total_matching"] > 0
        tx_id = data["items"][0]["tx_id"]

        detail_resp = client.get(f"/api/v1/reliability/transactions/{tx_id}")
        assert detail_resp.status_code == 200
        detail_json = detail_resp.json()
        assert detail_json["tx_id"] == tx_id
        assert len(detail_json["supporting_region"]["nodes"]) >= 1

        fig_resp = client.get("/api/v1/reliability/figures/reliability_vs_risk_scatter.png")
        assert fig_resp.status_code == 200
        assert fig_resp.headers["content-type"] == "image/png"
