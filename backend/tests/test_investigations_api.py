"""FastAPI integration and DB persistence tests for Phase 11 investigations."""

from collections.abc import Generator
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.api.deps import get_db_session, get_investigation_service
from app.core.config import Settings
from app.main import create_app
from app.services.investigation_service import InvestigationService
from ml_engine.tests.test_investigations import seed_synthetic_phase11_workspace


def test_investigations_api_prioritise_cases_feedback_and_history(
    tmp_path: Path, test_db_session: Session
) -> None:
    cfg = seed_synthetic_phase11_workspace(tmp_path)
    service = InvestigationService(config=cfg)
    app = create_app(Settings(APP_ENV="test", CORS_ORIGINS="http://localhost:5173"))

    def _override_db() -> Generator[Session, None, None]:
        yield test_db_session

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_investigation_service] = lambda: service

    with TestClient(app) as client:
        st0 = client.get("/api/v1/investigations/status")
        assert st0.status_code == 200
        assert st0.json()["inputs_ready"] is True
        assert st0.json()["investigations_ready"] is False
        assert "DECISION-SUPPORT" in st0.json()["decision_support_disclaimer"]

        run_resp = client.post("/api/v1/investigations/prioritise")
        assert run_resp.status_code == 200
        assert run_resp.json()["status"] == "completed"

        rep = client.get("/api/v1/investigations/report")
        assert rep.status_code == 200
        assert rep.json()["available"] is True
        assert rep.json()["report"]["exposure_supported"] is False

        cases = client.get("/api/v1/investigations/cases?capacity=15&limit=10")
        assert cases.status_code == 200
        cases_data = cases.json()
        assert cases_data["available"] is True
        assert cases_data["total_matching"] == 15
        cid = cases_data["items"][0]["case_id"]
        tx_id = cases_data["items"][0]["tx_id"]

        fb_resp = client.post(
            "/api/v1/investigations/feedback",
            json={
                "case_id": cid,
                "tx_id": tx_id,
                "disposition": "needs_more_evidence",
                "confidence": 0.75,
                "analyst_id": "analyst_qa_01",
                "notes": "Request counterparty verification before escalation.",
                "is_validated": True,
                "provenance": "simulated_qa_review",
            },
        )
        assert fb_resp.status_code == 200
        assert fb_resp.json()["case_id"] == cid
        assert fb_resp.json()["is_validated"] is True
        assert fb_resp.json()["is_simulated"] is True

        detail = client.get(f"/api/v1/investigations/cases/{cid}")
        assert detail.status_code == 200
        assert len(detail.json()["feedback_history"]) == 1

        hist = client.get("/api/v1/investigations/history")
        assert hist.status_code == 200
        assert hist.json()["total_feedback"] == 1
        assert hist.json()["validated_count"] == 1

        fig = client.get("/api/v1/investigations/figures/investigation_ranking_comparison.png")
        assert fig.status_code == 200
        assert fig.headers["content-type"] == "image/png"
