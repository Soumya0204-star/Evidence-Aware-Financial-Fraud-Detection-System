"""FastAPI integration and DB persistence tests for Phase 8 evidence acquisition."""

from collections.abc import Generator
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.api.deps import get_acquisition_service, get_db_session
from app.core.config import Settings
from app.main import create_app
from app.services.acquisition_service import AcquisitionService
from ml_engine.tests.test_acquisition import seed_synthetic_phase8_workspace


def test_acquisition_api_benchmark_execute_history_and_reset(
    tmp_path: Path, test_db_session: Session
) -> None:
    cfg = seed_synthetic_phase8_workspace(tmp_path)
    service = AcquisitionService(config=cfg)
    app = create_app(Settings(APP_ENV="test", CORS_ORIGINS="http://localhost:5173"))

    def _override_db() -> Generator[Session, None, None]:
        yield test_db_session

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_acquisition_service] = lambda: service

    with TestClient(app) as client:
        st0 = client.get("/api/v1/acquisition/status")
        assert st0.status_code == 200
        assert st0.json()["inputs_ready"] is True
        assert st0.json()["acquisition_ready"] is False

        bench = client.post("/api/v1/acquisition/benchmark", json={"model_key": "gat"})
        assert bench.status_code == 200
        assert bench.json()["status"] == "completed"

        rep = client.get("/api/v1/acquisition/report")
        assert rep.status_code == 200
        assert rep.json()["available"] is True
        assert len(rep.json()["report"]["strategy_comparison"]) == 8

        cands = client.get("/api/v1/acquisition/candidates?limit=10")
        assert cands.status_code == 200
        assert cands.json()["available"] is True
        assert cands.json()["total_matching"] > 0

        exec_resp = client.post(
            "/api/v1/acquisition/execute",
            json={
                "strategy": "selective_reliability_aware",
                "budget": 12.0,
                "formulation": "submodular_ratio",
                "model_key": "gat",
            },
        )
        assert exec_resp.status_code == 200
        exec_data = exec_resp.json()
        assert exec_data["requests_executed"] > 0
        assert exec_data["total_cost"] <= 12.0
        assert len(exec_data["events"]) == exec_data["requests_executed"]

        hist = client.get("/api/v1/acquisition/history")
        assert hist.status_code == 200
        hist_data = hist.json()
        assert len(hist_data["runs"]) == 1
        assert hist_data["runs"][0]["run_id"] == exec_data["run_id"]
        assert len(hist_data["recent_events"]) == exec_data["requests_executed"]

        fig = client.get("/api/v1/acquisition/figures/acquisition_budget_comparison.png")
        assert fig.status_code == 200
        assert fig.headers["content-type"] == "image/png"

        rst = client.post("/api/v1/acquisition/reset")
        assert rst.status_code == 200
        assert rst.json()["status"] == "reset"
