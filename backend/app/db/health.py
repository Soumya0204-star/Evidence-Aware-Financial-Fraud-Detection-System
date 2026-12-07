"""Database connectivity and health-check mechanism."""

from dataclasses import dataclass
import time

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session


@dataclass(slots=True)
class DatabaseHealthResult:
    """Structured result of a live database health check."""

    connected: bool
    dialect: str
    latency_ms: float | None
    server_version: str | None = None
    error: str | None = None


def check_database_health(db: Session) -> DatabaseHealthResult:
    """Execute a lightweight query to verify live database connectivity and latency."""
    bind = db.get_bind()
    dialect_name = bind.dialect.name if bind is not None else "unknown"
    start = time.perf_counter()

    try:
        scalar = db.execute(text("SELECT 1")).scalar_one()
        if scalar != 1:
            return DatabaseHealthResult(
                connected=False,
                dialect=dialect_name,
                latency_ms=None,
                error="Database health probe returned unexpected result.",
            )

        version: str | None = None
        if dialect_name == "postgresql":
            version_raw = db.execute(text("SELECT version()")).scalar_one_or_none()
            if version_raw is not None:
                version = str(version_raw).split(",")[0]
        elif dialect_name == "sqlite":
            version_raw = db.execute(text("SELECT sqlite_version()")).scalar_one_or_none()
            if version_raw is not None:
                version = f"SQLite {version_raw}"

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return DatabaseHealthResult(
            connected=True,
            dialect=dialect_name,
            latency_ms=elapsed_ms,
            server_version=version,
            error=None,
        )
    except SQLAlchemyError as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        raw_message = str(exc.__cause__ or exc).splitlines()[0]
        return DatabaseHealthResult(
            connected=False,
            dialect=dialect_name,
            latency_ms=elapsed_ms,
            server_version=None,
            error=raw_message[:240],
        )

