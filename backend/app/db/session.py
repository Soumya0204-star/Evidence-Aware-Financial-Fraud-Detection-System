"""SQLAlchemy engine and session factory configuration."""

from collections.abc import Generator
from typing import Any

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import get_settings, validate_database_url


def build_engine(
    database_url: str,
    pool_size: int = 5,
    max_overflow: int = 10,
    connect_timeout: int = 3,
) -> Engine:
    """Create a configured SQLAlchemy Engine for PostgreSQL (or SQLite in unit tests)."""
    url = validate_database_url(database_url)
    kwargs: dict[str, Any] = {"pool_pre_ping": True}

    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        if ":memory:" in url:
            kwargs["poolclass"] = StaticPool
    else:
        kwargs["pool_size"] = pool_size
        kwargs["max_overflow"] = max_overflow
        if url.startswith("postgresql"):
            kwargs["connect_args"] = {"connect_timeout": connect_timeout}

    return create_engine(url, **kwargs)


settings = get_settings()
engine = build_engine(
    database_url=settings.database_url,
    pool_size=settings.db_pool_size,
    max_overflow=settings.db_max_overflow,
    connect_timeout=settings.db_connect_timeout,
)

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
    class_=Session,
)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

