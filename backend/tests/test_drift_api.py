"""FastAPI integration tests for Phase 10 drift monitoring and cold-start routes."""

from collections.abc import Generator
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.api.deps import get_db_session, get_drift_service
from app.core.config import Settings
from app.main import create_app
from app.services.drift_service import DriftService
from ml_engine.tests.test_drift_and_cold_start import seed_synthetic_phase10_workspace


def test_drift_api_analyze_report_cold_start_and_figures(
    tmp_path: Path, test_db_session: Session
) -> None:
    cfg = seed_synthetic_phase10_workspace(tmp_path)
    service = DriftService(config=cfg)
    app = create_app(Settings(APP_ENV="test", CORS_ORIGINS="http://localhost:5173"))

    def _override_db() -> Generator[Session, None, None]:
        yield test_db_session

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_drift_service] = lambda: service

    with TestClient(app) as client:
        st0 = client.get("/api/v1/drift/status")
        assert st0.status_code == 200
        assert st0.json()["inputs_ready"] is True
        assert st0.json()["drift_ready"] is False

        run_resp = client.post("/api/v1/drift/analyze")
        assert run_resp.status_code == 200
        assert run_resp.json()["status"] == "completed"

        rep = client.get("/api/v1/drift/report")
        assert rep.status_code == 200
        assert rep.json()["available"] is True
        assert len(rep.json()["report"]["adaptation_evaluation"]["post_drift_strategies"]) == 4

        cs = client.get("/api/v1/drift/cold-start?limit=10")
        assert cs.status_code == 200
        assert cs.json()["available"] is True
        assert cs.json()["total_matching"] == 80

        fig = client.get("/api/v1/drift/figures/drift_temporal_timeline.png")
        assert fig.status_code == 200
        assert fig.headers["content-type"] == "image/png"
