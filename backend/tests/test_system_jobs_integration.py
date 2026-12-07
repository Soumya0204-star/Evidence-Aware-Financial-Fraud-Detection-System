"""Phase 12 full-stack integration tests: dashboard, settings persistence, jobs/WebSocket, and dossiers."""

from pathlib import Path
import time

from fastapi.testclient import TestClient

from app.services.job_manager import get_job_manager


def test_system_dashboard_aggregates_real_metrics_and_boundaries(client: TestClient) -> None:
    resp = client.get("/api/v1/system/dashboard")
    assert resp.status_code == 200
    data = resp.json()

    assert "pipeline_readiness" in data
    assert "persistence_counts" in data
    assert "data_boundaries" in data
    assert len(data["data_boundaries"]["actual_dataset_components"]) >= 1
    assert len(data["data_boundaries"]["simulated_components"]) >= 1
    assert "Single-tenant" in data["data_boundaries"]["auth_mode_note"]


def test_system_settings_persists_to_database_with_audit_trail(client: TestClient) -> None:
    initial = client.get("/api/v1/system/settings")
    assert initial.status_code == 200
    assert initial.json()["workbench"]["default_capacity"] == 100

    payload = {
        "default_capacity": 250,
        "default_acquisition_budget": 35.0,
        "polling_interval_ms": 2500,
        "reliability_warning_threshold": 0.72,
        "auto_refresh_jobs": True,
        "updated_by": "integration_test_analyst",
        "note": "Raise analyst review capacity for test run",
    }
    updated = client.put("/api/v1/system/settings", json=payload)
    assert updated.status_code == 200
    body = updated.json()
    assert body["workbench"]["default_capacity"] == 250
    assert body["workbench"]["default_acquisition_budget"] == 35.0
    assert len(body["recent_changes"]) >= 1
    assert body["recent_changes"][0]["updated_by"] == "integration_test_analyst"


def test_background_jobs_persistence_polling_and_websocket(client: TestClient) -> None:
    catalog_resp = client.get("/api/v1/jobs/catalog")
    assert catalog_resp.status_code == 200
    job_types = [entry["job_type"] for entry in catalog_resp.json()["jobs"]]
    assert "dataset_ingest" in job_types
    assert "investigation_prioritise" in job_types

    bad_resp = client.post("/api/v1/jobs", json={"job_type": "nonexistent_stage"})
    assert bad_resp.status_code == 400
    assert bad_resp.json()["error"]["code"] == "UNKNOWN_JOB_TYPE"

    manager = get_job_manager()
    manager.register_handler(
        "dataset_ingest",
        lambda params, db: {"status": "completed", "verified_rows": 203769},
    )
    try:
        with client.websocket_connect("/api/v1/jobs/ws") as ws:
            hello = ws.receive_json()
            assert hello["event"] == "connected"

            enqueue_resp = client.post(
                "/api/v1/jobs",
                json={"job_type": "dataset_ingest", "triggered_by": "pytest_ws"},
            )
            assert enqueue_resp.status_code == 202
            job_id = enqueue_resp.json()["job_id"]

            seen_events = []
            deadline = time.time() + 5.0
            while time.time() < deadline:
                msg = ws.receive_json()
                seen_events.append(msg.get("event"))
                if msg.get("event") == "job_completed" and msg.get("job", {}).get("job_id") == job_id:
                    break

            assert "job_completed" in seen_events

        poll_resp = client.get(f"/api/v1/jobs/{job_id}")
        assert poll_resp.status_code == 200
        job_data = poll_resp.json()
        assert job_data["status"] == "completed"
        assert job_data["progress_pct"] == 100.0
        assert job_data["result_summary"]["verified_rows"] == 203769

        list_resp = client.get("/api/v1/jobs")
        assert list_resp.status_code == 200
        assert any(item["job_id"] == job_id for item in list_resp.json()["items"])
    finally:
        manager.clear_custom_handlers()


def test_transaction_dossier_endpoint_returns_unified_data_or_404(client: TestClient) -> None:
    missing = client.get("/api/v1/transactions/999999999999/dossier")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "TRANSACTION_NOT_FOUND"

    processed_csv = Path("data/processed/transactions_clean.csv")
    if processed_csv.exists():
        search_resp = client.get("/api/v1/transactions?split=test&limit=1")
        assert search_resp.status_code == 200
        items = search_resp.json()["items"]
        if items:
            tx_id = items[0]["tx_id"]
            dossier_resp = client.get(f"/api/v1/transactions/{tx_id}/dossier")
            assert dossier_resp.status_code == 200
            dossier = dossier_resp.json()
            assert dossier["found"] is True
            assert dossier["tx_id"] == tx_id
            assert dossier["data_origins"]["record"] == "actual_elliptic_dataset"
