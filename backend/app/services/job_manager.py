"""Background job orchestration service with PostgreSQL persistence and WebSocket push."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import logging
import threading
import uuid
from collections.abc import Callable
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import BackgroundJobRecord

logger = logging.getLogger(__name__)


JOB_CATALOG: list[dict[str, str]] = [
    {
        "job_type": "dataset_ingest",
        "title": "Dataset Ingestion & Validation",
        "phase": "Phase 1",
        "description": "Validate Elliptic CSVs, apply chronological splits, and generate audit statistics.",
        "estimated_duration": "15-35s",
    },
    {
        "job_type": "graph_build",
        "title": "Temporal Graph Construction",
        "phase": "Phase 2",
        "description": "Build global and split-safe cumulative/snapshot transaction graphs.",
        "estimated_duration": "20-45s",
    },
    {
        "job_type": "baselines_train",
        "title": "Conventional ML Baselines",
        "phase": "Phase 3",
        "description": "Train and evaluate Logistic Regression, Random Forest, and XGBoost baselines.",
        "estimated_duration": "30-90s",
    },
    {
        "job_type": "gnn_train",
        "title": "GNN Training (GraphSAGE & GAT)",
        "phase": "Phase 4",
        "description": "Train GraphSAGE and GAT with class-imbalance weighting and chronological evaluation.",
        "estimated_duration": "60-180s",
    },
    {
        "job_type": "group_analysis",
        "title": "Suspicious Group Analysis",
        "phase": "Phase 5",
        "description": "Extract suspicious subgraphs, structural motifs, and matched benign control groups.",
        "estimated_duration": "15-40s",
    },
    {
        "job_type": "provenance_sim",
        "title": "Partial Observability Simulation",
        "phase": "Phase 6",
        "description": "Simulate random, delayed, and selective missingness across 5%-40% observability levels.",
        "estimated_duration": "20-50s",
    },
    {
        "job_type": "reliability_assess",
        "title": "Evidence Reliability Assessment",
        "phase": "Phase 7",
        "description": "Measure prediction stability, calibration, evidence coverage, and missing-edge sensitivity.",
        "estimated_duration": "30-75s",
    },
    {
        "job_type": "evidence_acquisition",
        "title": "Selective Evidence Acquisition",
        "phase": "Phase 8",
        "description": "Run budget-constrained utility-per-cost retrieval comparison against baselines.",
        "estimated_duration": "20-50s",
    },
    {
        "job_type": "drift_monitor",
        "title": "Temporal Drift & Cold-Start Monitor",
        "phase": "Phase 10",
        "description": "Run ADWIN/Page-Hinkley drift detection and low-history cold-start evaluation.",
        "estimated_duration": "20-55s",
    },
    {
        "job_type": "investigation_prioritise",
        "title": "Investigation Queue Prioritisation",
        "phase": "Phase 11",
        "description": "Compute capacity-constrained priority rankings and validated feedback updates.",
        "estimated_duration": "35-110s",
    },
]

_CATALOG_MAP = {item["job_type"]: item for item in JOB_CATALOG}


def _default_handler(job_type: str, params: dict[str, Any], db: Session | None) -> dict[str, Any]:
    """Execute the requested ML/backend pipeline stage synchronously inside a worker thread."""
    if job_type == "dataset_ingest":
        from app.services.dataset_service import DatasetService

        res = DatasetService().run_ingestion(db=db)
        audit = res.get("audit") or {}
        return {
            "status": res.get("status"),
            "summary_metrics": audit.get("summary_metrics", {}),
        }
    if job_type == "graph_build":
        from app.services.graph_service import GraphService

        res = GraphService().build_graph()
        return {"status": res.get("status"), "message": res.get("message")}
    if job_type == "baselines_train":
        from app.services.model_service import BaselineModelService

        res = BaselineModelService().train_and_evaluate()
        return {"status": res.get("status"), "message": res.get("message")}
    if job_type == "gnn_train":
        from app.services.gnn_service import GNNService

        res = GNNService().train_and_evaluate()
        return {"status": res.get("status"), "message": res.get("message")}
    if job_type == "group_analysis":
        from app.services.group_service import GroupAnalysisService

        res = GroupAnalysisService().run_analysis()
        return {"status": res.get("status"), "message": res.get("message")}
    if job_type == "provenance_sim":
        from app.services.provenance_service import ProvenanceService

        mechanism = str(params.get("mechanism", "random"))
        rate = float(params.get("missing_rate", 0.2))
        res = ProvenanceService().simulate(mechanism=mechanism, missing_rate=rate)
        return {"status": res.get("status"), "mechanism": mechanism, "missing_rate": rate}
    if job_type == "reliability_assess":
        from app.services.reliability_service import ReliabilityService

        res = ReliabilityService().assess()
        return {"status": res.get("status"), "message": res.get("message")}
    if job_type == "evidence_acquisition":
        from app.services.acquisition_service import AcquisitionService

        res = AcquisitionService().run_benchmark()
        return {"status": res.get("status"), "message": res.get("message")}
    if job_type == "drift_monitor":
        from app.services.drift_service import DriftService

        res = DriftService().run_analysis()
        return {"status": res.get("status"), "message": res.get("message")}
    if job_type == "investigation_prioritise":
        from app.services.investigation_service import InvestigationService

        res = InvestigationService().run_prioritisation()
        return {"status": res.get("status"), "message": res.get("message")}
    raise ValueError(f"Unsupported job_type '{job_type}'.")


def _serialize_record(record: BackgroundJobRecord) -> dict[str, Any]:
    try:
        params = json.loads(record.params_json or "{}")
    except json.JSONDecodeError:
        params = {}
    try:
        result_summary = json.loads(record.result_summary_json) if record.result_summary_json else None
    except json.JSONDecodeError:
        result_summary = None

    return {
        "job_id": record.job_id,
        "job_type": record.job_type,
        "title": record.title,
        "status": record.status,
        "progress_pct": round(float(record.progress_pct), 1),
        "current_stage": record.current_stage,
        "params": params,
        "result_summary": result_summary,
        "error_message": record.error_message,
        "triggered_by": record.triggered_by,
        "created_at": record.created_at,
        "started_at": record.started_at,
        "completed_at": record.completed_at,
        "updated_at": record.updated_at,
    }


def _json_safe_payload(item: dict[str, Any]) -> dict[str, Any]:
    out = dict(item)
    for dt_key in ("created_at", "started_at", "completed_at", "updated_at"):
        val = out.get(dt_key)
        if isinstance(val, datetime):
            out[dt_key] = val.isoformat()
    return out


class JobManager:
    """Thread-pool background job runner with DB persistence and WebSocket broadcasting."""

    def __init__(self, max_workers: int = 2) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="eafd_job")
        self._lock = threading.Lock()
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = set()
        self._custom_handlers: dict[str, Callable[[dict[str, Any], Session | None], dict[str, Any]]] = {}

    def register_handler(
        self,
        job_type: str,
        handler: Callable[[dict[str, Any], Session | None], dict[str, Any]],
    ) -> None:
        """Allow tests or extensions to override a job handler."""
        self._custom_handlers[job_type] = handler

    def clear_custom_handlers(self) -> None:
        self._custom_handlers.clear()

    def get_catalog(self) -> list[dict[str, str]]:
        return list(JOB_CATALOG)

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=100)
        with self._lock:
            self._subscribers.add((loop, queue))
        return queue

    def unsubscribe(self, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers.discard((loop, queue))

    def _broadcast(self, event_type: str, item: dict[str, Any]) -> None:
        payload = {"event": event_type, "job": _json_safe_payload(item)}
        with self._lock:
            subs = list(self._subscribers)
        for loop, queue in subs:
            if loop.is_closed():
                continue
            try:
                loop.call_soon_threadsafe(queue.put_nowait, payload)
            except Exception:
                pass

    def _run_worker(
        self,
        job_id: str,
        job_type: str,
        params: dict[str, Any],
        engine: Engine | None,
    ) -> None:
        SessionFactory = (
            sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
            if engine is not None
            else None
        )

        def _update_row(**fields: Any) -> dict[str, Any] | None:
            if SessionFactory is None:
                return None
            with SessionFactory() as session:
                row = session.execute(
                    select(BackgroundJobRecord).where(BackgroundJobRecord.job_id == job_id)
                ).scalar_one_or_none()
                if row is None:
                    return None
                for key, val in fields.items():
                    setattr(row, key, val)
                row.updated_at = datetime.now(timezone.utc)
                session.commit()
                session.refresh(row)
                return _serialize_record(row)

        started = _update_row(
            status="running",
            progress_pct=20.0,
            current_stage=f"Executing {job_type}",
            started_at=datetime.now(timezone.utc),
        )
        if started:
            self._broadcast("job_updated", started)

        try:
            with SessionFactory() if SessionFactory else _null_context() as worker_db:
                handler = self._custom_handlers.get(job_type)
                if handler is not None:
                    summary = handler(params, worker_db)
                else:
                    summary = _default_handler(job_type, params, worker_db)

            completed = _update_row(
                status="completed",
                progress_pct=100.0,
                current_stage="Completed",
                result_summary_json=json.dumps(summary, default=str),
                completed_at=datetime.now(timezone.utc),
            )
            if completed:
                self._broadcast("job_completed", completed)
        except Exception as exc:
            logger.exception("Background job %s (%s) failed: %s", job_id, job_type, exc)
            detail_msg = getattr(exc, "detail", None)
            err_text = (
                detail_msg.get("message")
                if isinstance(detail_msg, dict) and "message" in detail_msg
                else str(exc)
            )
            failed = _update_row(
                status="failed",
                progress_pct=100.0,
                current_stage="Failed",
                error_message=err_text[:1000],
                completed_at=datetime.now(timezone.utc),
            )
            if failed:
                self._broadcast("job_failed", failed)

    def enqueue_job(
        self,
        db: Session,
        job_type: str,
        params: dict[str, Any] | None = None,
        triggered_by: str = "analyst_workbench",
    ) -> dict[str, Any]:
        meta = _CATALOG_MAP.get(job_type)
        if meta is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "code": "UNKNOWN_JOB_TYPE",
                    "message": f"Unsupported job_type '{job_type}'. Valid types: {', '.join(_CATALOG_MAP.keys())}",
                },
            )

        now = datetime.now(timezone.utc)
        job_id = f"job-{uuid.uuid4().hex[:12]}"
        clean_params = params or {}

        record = BackgroundJobRecord(
            job_id=job_id,
            job_type=job_type,
            title=meta["title"],
            status="queued",
            progress_pct=0.0,
            current_stage="Queued for background worker",
            params_json=json.dumps(clean_params),
            triggered_by=triggered_by,
            created_at=now,
            updated_at=now,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        serialized = _serialize_record(record)
        self._broadcast("job_queued", serialized)

        bind = db.get_bind()
        engine = bind if isinstance(bind, Engine) else None
        self._executor.submit(self._run_worker, job_id, job_type, clean_params, engine)
        return serialized

    def list_jobs(
        self,
        db: Session,
        status_filter: str | None = None,
        job_type: str | None = None,
        limit: int = 30,
    ) -> dict[str, Any]:
        stmt = select(BackgroundJobRecord).order_by(BackgroundJobRecord.id.desc())
        if status_filter:
            stmt = stmt.where(BackgroundJobRecord.status == status_filter)
        if job_type:
            stmt = stmt.where(BackgroundJobRecord.job_type == job_type)
        rows = db.execute(stmt.limit(limit)).scalars().all()
        active_rows = (
            db.execute(
                select(BackgroundJobRecord).where(
                    BackgroundJobRecord.status.in_(["queued", "running"])
                )
            )
            .scalars()
            .all()
        )
        return {
            "total": len(rows),
            "active_count": len(active_rows),
            "items": [_serialize_record(row) for row in rows],
        }

    def get_job(self, db: Session, job_id: str) -> dict[str, Any]:
        row = db.execute(
            select(BackgroundJobRecord).where(BackgroundJobRecord.job_id == job_id)
        ).scalar_one_or_none()
        if row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "JOB_NOT_FOUND", "message": f"Job '{job_id}' not found."},
            )
        return _serialize_record(row)


class _null_context:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: object) -> None:
        return None


_JOB_MANAGER = JobManager()


def get_job_manager() -> JobManager:
    return _JOB_MANAGER
