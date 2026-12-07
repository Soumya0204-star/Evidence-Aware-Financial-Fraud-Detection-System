"""Tests for FastAPI health checks, CORS headers, and system overview endpoints."""

from collections.abc import Generator
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.api.deps import get_db_session
from app.core.config import Settings
from app.main import create_app


def test_root_endpoint(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    payload = response.json()
    assert payload["health"] == "/api/v1/health"
    assert payload["docs"] == "/docs"


def test_liveness_probe(client: TestClient) -> None:
    response = client.get("/api/v1/health/live")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert "timestamp" in payload


def test_health_endpoint_healthy(client: TestClient) -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["database"]["connected"] is True
    assert payload["database"]["latency_ms"] is not None
    assert payload["ml_engine"]["available"] is True
    assert payload["ml_engine"]["models_initialized"] is False


def test_database_health_endpoint_ok(client: TestClient) -> None:
    response = client.get("/api/v1/health/db")
    assert response.status_code == 200
    payload = response.json()
    assert payload["connected"] is True
    assert payload["error"] is None


def test_health_endpoints_when_database_unreachable() -> None:
    mock_session = MagicMock(spec=Session)
    mock_bind = MagicMock()
    mock_bind.dialect.name = "postgresql"
    mock_session.get_bind.return_value = mock_bind
    mock_session.execute.side_effect = OperationalError(
        "SELECT 1",
        {},
        Exception("connection to server at 'postgres' port 5432 failed: Connection refused"),
    )

    settings = Settings(
        APP_ENV="test",
        DATABASE_URL="postgresql+psycopg://fraud_user:secret@postgres:5432/fraud_detection",
        CORS_ORIGINS="http://localhost:5173",
    )
    app = create_app(custom_settings=settings)

    def _override_broken_db() -> Generator[Session, None, None]:
        yield mock_session

    app.dependency_overrides[get_db_session] = _override_broken_db
    with TestClient(app) as broken_client:
        health_resp = broken_client.get("/api/v1/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "degraded"
        assert health_data["database"]["connected"] is False
        assert "Connection refused" in (health_data["database"]["error"] or "")

        db_resp = broken_client.get("/api/v1/health/db")
        assert db_resp.status_code == 503
        assert db_resp.json()["error"]["code"] == "DATABASE_UNAVAILABLE"


def test_system_overview_contains_all_fourteen_modules(client: TestClient) -> None:
    response = client.get("/api/v1/system/overview")
    assert response.status_code == 200
    payload = response.json()
    assert "***" in payload["database_target"]
    assert "secret_pass" not in payload["database_target"]

    module_names = [m["name"] for m in payload["modules"]]
    expected_names = [
        "Overview Dashboard",
        "Dataset Management",
        "Transaction Investigation",
        "Graph Explorer",
        "Fraud Detection",
        "Suspicious Groups",
        "Provenance & Observability",
        "Evidence Reliability",
        "Selective Evidence Acquisition",
        "Incremental Graph Updates",
        "Drift & Cold-Start",
        "Investigation Queue",
        "Model Evaluation",
        "Settings & Job Monitoring",
    ]
    assert module_names == expected_names


def test_cors_allows_configured_frontend_origin(client: TestClient) -> None:
    response = client.options(
        "/api/v1/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"

