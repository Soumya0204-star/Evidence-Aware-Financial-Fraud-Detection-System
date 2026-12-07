"""SQLAlchemy ORM model for recording dataset ingestion & audit runs."""

from datetime import datetime, timezone

from sqlalchemy import DateTime, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class DatasetIngestionRun(Base):
    """Persists Phase 1 dataset ingestion and validation audit history."""

    __tablename__ = "dataset_ingestion_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_name: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    clean_transactions: Mapped[int | None] = mapped_column(Integer, nullable=True)
    clean_edges: Mapped[int | None] = mapped_column(Integer, nullable=True)
    illicit_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    licit_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    unknown_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
