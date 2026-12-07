"""FastAPI integration tests for Phase 5 suspicious group routes."""

from collections.abc import Generator
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.api.deps import get_db_session, get_group_service
from app.core.config import Settings
from app.main import create_app
from app.services.group_service import GroupAnalysisService
from ml_engine.tests.test_group_analysis import _seed_synthetic_graph_and_preds


def test_groups_api_analyze_report_list_and_detail(
    tmp_path: Path, test_db_session: Session
) -> None:
    cfg = _seed_synthetic_graph_and_preds(tmp_path)
    service = GroupAnalysisService(config=cfg)
    app = create_app(Settings(APP_ENV="test", CORS_ORIGINS="http://localhost:5173"))

    def _override_db() -> Generator[Session, None, None]:
        yield test_db_session

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_group_service] = lambda: service

    with TestClient(app) as client:
        st0 = client.get("/api/v1/groups/status")
        assert st0.status_code == 200
        assert st0.json()["inputs_ready"] is True
        assert st0.json()["groups_ready"] is False

        run_resp = client.post("/api/v1/groups/analyze")
        assert run_resp.status_code == 200
        assert run_resp.json()["status"] == "completed"

        rep_resp = client.get("/api/v1/groups/report")
        assert rep_resp.status_code == 200
        assert rep_resp.json()["available"] is True
        assert rep_resp.json()["report"]["evaluation"]["explicit_group_labels_available"] is False

        list_resp = client.get("/api/v1/groups?group_type=suspicious")
        assert list_resp.status_code == 200
        list_data = list_resp.json()
        assert list_data["total_matching"] == 1
        gid = list_data["items"][0]["group_id"]

        detail_resp = client.get(f"/api/v1/groups/{gid}")
        assert detail_resp.status_code == 200
        assert detail_resp.json()["group_id"] == gid
        assert len(detail_resp.json()["members"]) == 4

        fig_resp = client.get("/api/v1/groups/figures/group_risk_distribution.png")
        assert fig_resp.status_code == 200
        assert fig_resp.headers["content-type"] == "image/png"
