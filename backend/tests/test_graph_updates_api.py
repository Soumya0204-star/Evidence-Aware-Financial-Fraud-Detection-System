"""FastAPI integration, job polling, and DB history tests for Phase 9 graph updates."""

from collections.abc import Generator
from pathlib import Path
import time

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.api.deps import get_db_session, get_graph_update_service
from app.core.config import Settings
from app.main import create_app
from app.services.graph_update_service import GraphUpdateService
from ml_engine.tests.test_incremental_update import seed_synthetic_phase9_workspace


def test_graph_updates_api_job_polling_submit_history_and_reset(
    tmp_path: Path, test_db_session: Session
) -> None:
    cfg = seed_synthetic_phase9_workspace(tmp_path)
    service = GraphUpdateService(config=cfg)
    app = create_app(Settings(APP_ENV="test", CORS_ORIGINS="http://localhost:5173"))

    def _override_db() -> Generator[Session, None, None]:
        yield test_db_session

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_graph_update_service] = lambda: service

    with TestClient(app) as client:
        st0 = client.get("/api/v1/graph-updates/status")
        assert st0.status_code == 200
        assert st0.json()["inputs_ready"] is True
        assert st0.json()["updates_ready"] is False

        # Start async benchmark job & poll until completed
        job_start = client.post("/api/v1/graph-updates/benchmark/start", json={"model_key": "gat"})
        assert job_start.status_code == 200
        job_id = job_start.json()["job_id"]

        final_job = None
        for _ in range(40):
            poll = client.get(f"/api/v1/graph-updates/jobs/{job_id}")
            assert poll.status_code == 200
            final_job = poll.json()
            if final_job["status"] in ("completed", "failed"):
                break
            time.sleep(0.2)
        assert final_job is not None
        assert final_job["status"] == "completed"

        rep = client.get("/api/v1/graph-updates/report")
        assert rep.status_code == 200
        assert rep.json()["available"] is True

        sub = client.post(
            "/api/v1/graph-updates/submit",
            json={
                "sample_valid_count": 4,
                "include_invalid_demo": True,
                "verify_full_equivalence": True,
                "model_key": "gat",
            },
        )
        assert sub.status_code == 200
        sub_data = sub.json()
        assert sub_data["accepted_count"] >= 1
        assert sub_data["rejected_count"] >= 1
        assert sub_data["recomputation"]["max_abs_diff_vs_full"] < 1e-4

        hist = client.get("/api/v1/graph-updates/history")
        assert hist.status_code == 200
        hist_data = hist.json()
        assert len(hist_data["runs"]) == 1
        assert hist_data["runs"][0]["update_id"] == sub_data["update_id"]

        fig = client.get("/api/v1/graph-updates/figures/incremental_update_benchmark.png")
        assert fig.status_code == 200
        assert fig.headers["content-type"] == "image/png"

        rst = client.post("/api/v1/graph-updates/reset")
        assert rst.status_code == 200
        assert rst.json()["status"] == "reset"
