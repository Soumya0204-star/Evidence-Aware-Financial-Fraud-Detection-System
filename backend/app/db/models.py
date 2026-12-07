"""SQLAlchemy ORM models for persisting Phase 8 evidence acquisition history."""

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class AcquisitionRun(Base):
    """Persisted record of one simulated budgeted acquisition execution."""

    __tablename__ = "acquisition_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    strategy: Mapped[str] = mapped_column(String(64), nullable=False)
    formulation: Mapped[str] = mapped_column(String(64), nullable=False)
    budget: Mapped[float] = mapped_column(Float, nullable=False)
    requests_executed: Mapped[int] = mapped_column(Integer, nullable=False)
    verified_count: Mapped[int] = mapped_column(Integer, nullable=False)
    rejected_count: Mapped[int] = mapped_column(Integer, nullable=False)
    total_cost: Mapped[float] = mapped_column(Float, nullable=False)
    cumulative_reliability_gain: Mapped[float] = mapped_column(Float, nullable=False)
    touched_reliability_gain: Mapped[float] = mapped_column(Float, nullable=False)
    hr_lr_reduction: Mapped[int] = mapped_column(Integer, nullable=False)
    before_mean_reliability: Mapped[float] = mapped_column(Float, nullable=False)
    after_mean_reliability: Mapped[float] = mapped_column(Float, nullable=False)


class AcquisitionEventRecord(Base):
    """Persisted per-relationship retrieval and verification audit entry."""

    __tablename__ = "acquisition_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    edge_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    src_tx_id: Mapped[int] = mapped_column(Integer, nullable=False)
    dst_tx_id: Mapped[int] = mapped_column(Integer, nullable=False)
    prior_state: Mapped[str] = mapped_column(String(32), nullable=False)
    cost: Mapped[float] = mapped_column(Float, nullable=False)
    expected_delta_q: Mapped[float] = mapped_column(Float, nullable=False)
    utility_per_cost: Mapped[float] = mapped_column(Float, nullable=False)
    verified: Mapped[bool] = mapped_column(Boolean, nullable=False)
    verification_message: Mapped[str] = mapped_column(Text, nullable=False)
    selection_reason: Mapped[str] = mapped_column(Text, nullable=False)
    affected_groups: Mapped[str] = mapped_column(String(256), default="", nullable=False)


class GraphUpdateRun(Base):
    """Persisted record of one verified incremental graph update submission."""

    __tablename__ = "graph_update_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    update_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    total_submitted: Mapped[int] = mapped_column(Integer, nullable=False)
    accepted_count: Mapped[int] = mapped_column(Integer, nullable=False)
    rejected_count: Mapped[int] = mapped_column(Integer, nullable=False)
    edges_before: Mapped[int] = mapped_column(Integer, nullable=False)
    edges_after: Mapped[int] = mapped_column(Integer, nullable=False)
    affected_nodes_count: Mapped[int] = mapped_column(Integer, nullable=False)
    recomputed_nodes_count: Mapped[int] = mapped_column(Integer, nullable=False)
    incremental_latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    full_latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    speedup_ratio: Mapped[float] = mapped_column(Float, nullable=False)
    max_abs_diff_vs_full: Mapped[float] = mapped_column(Float, nullable=False)
    decision_flips_count: Mapped[int] = mapped_column(Integer, nullable=False)


class GraphUpdateOutcomeRecord(Base):
    """Persisted per-record verification status for each graph update attempt."""

    __tablename__ = "graph_update_outcomes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    update_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    edge_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    src_tx_id: Mapped[int] = mapped_column(Integer, nullable=False)
    dst_tx_id: Mapped[int] = mapped_column(Integer, nullable=False)
    timestep: Mapped[int] = mapped_column(Integer, nullable=False)
    source: Mapped[str] = mapped_column(String(128), nullable=False)
    accepted: Mapped[bool] = mapped_column(Boolean, nullable=False)
    status: Mapped[str] = mapped_column(String(48), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)


class InvestigationFeedbackRecord(Base):
    """Persisted hypothetical investigator disposition and validation provenance."""

    __tablename__ = "investigation_feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    feedback_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    case_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    tx_id: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    disposition: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    analyst_id: Mapped[str] = mapped_column(String(64), nullable=False)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    is_validated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    provenance: Mapped[str] = mapped_column(String(128), nullable=False)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class BackgroundJobRecord(Base):
    """Persisted background execution log for long-running ML/graph pipeline tasks."""

    __tablename__ = "background_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    job_type: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    title: Mapped[str] = mapped_column(String(160), nullable=False)
    status: Mapped[str] = mapped_column(String(32), index=True, nullable=False, default="queued")
    progress_pct: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    current_stage: Mapped[str] = mapped_column(String(160), nullable=False, default="Queued")
    params_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    result_summary_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    triggered_by: Mapped[str] = mapped_column(String(64), nullable=False, default="analyst_workbench")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class SystemSettingsRecord(Base):
    """Persisted operational workbench settings and change audit trail."""

    __tablename__ = "system_settings_audit"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    setting_key: Mapped[str] = mapped_column(String(64), index=True, nullable=False, default="default_profile")
    default_capacity: Mapped[int] = mapped_column(Integer, nullable=False, default=100)
    default_acquisition_budget: Mapped[float] = mapped_column(Float, nullable=False, default=15.0)
    polling_interval_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=4000)
    reliability_warning_threshold: Mapped[float] = mapped_column(Float, nullable=False, default=0.65)
    auto_refresh_jobs: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    updated_by: Mapped[str] = mapped_column(String(64), nullable=False, default="system")
    note: Mapped[str] = mapped_column(Text, nullable=False, default="")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

