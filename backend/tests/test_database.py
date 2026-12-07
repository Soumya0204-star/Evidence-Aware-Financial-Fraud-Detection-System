"""Tests for SQLAlchemy configuration, ORM metadata, and DB health checks."""

import os

import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import Session

from app.core.config import mask_database_url, validate_database_url
from app.db.health import check_database_health
from app.db.session import build_engine
from app.models.system import SystemCheckLog


def test_mask_database_url_hides_password() -> None:
    raw = "postgresql+psycopg://fraud_user:super_secret@postgres:5432/fraud_detection"
    masked = mask_database_url(raw)
    assert "super_secret" not in masked
    assert "fraud_user:***@postgres:5432/fraud_detection" in masked


def test_validate_database_url_rejects_empty() -> None:
    with pytest.raises(ValueError):
        validate_database_url("   ")


def test_orm_model_table_created_and_persists_row(test_db_session: Session) -> None:
    inspector = inspect(test_db_session.get_bind())
    assert "system_check_logs" in inspector.get_table_names()

    row = SystemCheckLog(
        service_name="eafd-backend",
        status="healthy",
        app_version="0.1.0",
    )
    test_db_session.add(row)
    test_db_session.commit()
    test_db_session.refresh(row)

    assert row.id is not None
    assert row.service_name == "eafd-backend"


def test_check_database_health_returns_latency(test_db_session: Session) -> None:
    result = check_database_health(test_db_session)
    assert result.connected is True
    assert result.dialect == "sqlite"
    assert result.latency_ms is not None and result.latency_ms >= 0.0
    assert result.server_version is not None


def test_build_engine_supports_postgresql_url() -> None:
    engine = build_engine(
        "postgresql+psycopg://fraud_user:pass@localhost:5432/fraud_detection"
    )
    assert engine.dialect.name == "postgresql"
    engine.dispose()


@pytest.mark.skipif(
    not os.getenv("TEST_POSTGRES_URL"),
    reason="Set TEST_POSTGRES_URL to run live PostgreSQL integration verification.",
)
def test_live_postgresql_connection() -> None:
    pg_url = os.environ["TEST_POSTGRES_URL"]
    engine = create_engine(pg_url, pool_pre_ping=True)
    with Session(engine) as session:
        result = check_database_health(session)
        assert result.connected is True
        assert result.dialect == "postgresql"
    engine.dispose()

