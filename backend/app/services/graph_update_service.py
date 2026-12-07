"""Service layer for Phase 9 verified incremental graph updating, jobs, and history."""

from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Any
from uuid import uuid4

from fastapi import HTTPException, status
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.db.base import Base
from app.db.models import GraphUpdateOutcomeRecord, GraphUpdateRun
from ml_engine.incremental_update import (
    IncrementalDataNotReadyError,
    IncrementalUpdateError,
    Phase9Config,
    get_updates_status,
    load_phase9_config,
    load_updates_report,
    reset_update_workspace,
    run_phase9_benchmark_pipeline,
    submit_and_verify_updates,
)

ALLOWED_UPDATE_FIGURES = {"incremental_update_benchmark.png"}


class GraphUpdateService:
    """Handles record verification, incremental graph updates, job polling, and DB history."""

    def __init__(self, config: Phase9Config | None = None) -> None:
        self._config = config or load_phase9_config()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._jobs_lock = threading.Lock()

    def get_status(self) -> dict[str, Any]:
        return get_updates_status(self._config)

    def run_benchmark_sync(self, model_key: str = "gat") -> dict[str, Any]:
        try:
            report = run_phase9_benchmark_pipeline(config=self._config, model_key=model_key)
        except IncrementalDataNotReadyError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "UPDATE_INPUTS_NOT_READY", "message": str(exc)},
            ) from exc
        except IncrementalUpdateError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"code": "UPDATE_BENCHMARK_FAILED", "message": str(exc)},
            ) from exc

        return {
            "status": "completed",
            "message": "Phase 9 incremental vs. full graph benchmark completed.",
            "report": report,
        }

    def start_benchmark_job(self, model_key: str = "gat") -> dict[str, Any]:
        """Launch asynchronous benchmark job tracked via job-status polling."""
        job_id = f"updjob_{uuid4().hex[:10]}"
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._jobs_lock:
            self._jobs[job_id] = {
                "job_id": job_id,
                "status": "running",
                "progress_pct": 10,
                "message": "Benchmarking incremental k-hop vs. full graph recomputation...",
                "started_at": now_iso,
                "completed_at": None,
                "error": None,
            }

        def _worker() -> None:
            try:
                run_phase9_benchmark_pipeline(config=self._config, model_key=model_key)
                with self._jobs_lock:
                    self._jobs[job_id].update(
                        {
                            "status": "completed",
                            "progress_pct": 100,
                            "message": "Phase 9 incremental update benchmarks completed.",
                            "completed_at": datetime.now(timezone.utc).isoformat(),
                        }
                    )
            except Exception as exc:
                with self._jobs_lock:
                    self._jobs[job_id].update(
                        {
                            "status": "failed",
                            "progress_pct": 100,
                            "message": "Benchmark job failed.",
                            "completed_at": datetime.now(timezone.utc).isoformat(),
                            "error": str(exc),
                        }
                    )

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        with self._jobs_lock:
            return dict(self._jobs[job_id])

    def get_job_status(self, job_id: str) -> dict[str, Any]:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail={"code": "JOB_NOT_FOUND", "message": f"Job '{job_id}' not found."},
                )
            return dict(job)

    def get_report(self) -> dict[str, Any]:
        report = load_updates_report(self._config)
        return {"available": report is not None, "report": report}

    def submit_updates(
        self,
        db: Session,
        records: list[dict[str, Any]] | None = None,
        sample_valid_count: int = 10,
        include_invalid_demo: bool = True,
        verify_full_equivalence: bool = True,
        model_key: str = "gat",
    ) -> dict[str, Any]:
        try:
            res = submit_and_verify_updates(
                config=self._config,
                records=records,
                sample_valid_count=sample_valid_count,
                include_invalid_demo=include_invalid_demo,
                verify_full_equivalence=verify_full_equivalence,
                model_key=model_key,
            )
        except IncrementalDataNotReadyError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "UPDATE_INPUTS_NOT_READY", "message": str(exc)},
            ) from exc

        update_id = f"upd_{uuid4().hex[:10]}"
        bind = db.get_bind()
        if bind is not None:
            Base.metadata.create_all(bind=bind)

        rec = res["recomputation"]
        db.add(
            GraphUpdateRun(
                update_id=update_id,
                total_submitted=int(res["total_submitted"]),
                accepted_count=int(res["accepted_count"]),
                rejected_count=int(res["rejected_count"]),
                edges_before=int(res["edges_before"]),
                edges_after=int(res["edges_after"]),
                affected_nodes_count=int(rec["affected_nodes_count"]),
                recomputed_nodes_count=int(rec["recomputed_nodes_count"]),
                incremental_latency_ms=float(rec["incremental_latency_ms"]),
                full_latency_ms=float(rec["full_latency_ms"]),
                speedup_ratio=float(rec["speedup_ratio"]),
                max_abs_diff_vs_full=float(rec["max_abs_diff_vs_full"]),
                decision_flips_count=int(rec["decision_flips_count"]),
            )
        )
        for out in res["outcomes"]:
            db.add(
                GraphUpdateOutcomeRecord(
                    update_id=update_id,
                    edge_id=str(out["edge_id"]),
                    src_tx_id=int(out["src_tx_id"]),
                    dst_tx_id=int(out["dst_tx_id"]),
                    timestep=int(out["timestep"]),
                    source=str(out["source"]),
                    accepted=bool(out["accepted"]),
                    status=str(out["status"]),
                    reason=str(out["reason"]),
                )
            )
        db.commit()
        return {"update_id": update_id, **res}

    def get_history(self, db: Session, limit: int = 20) -> dict[str, Any]:
        bind = db.get_bind()
        if bind is not None:
            Base.metadata.create_all(bind=bind)

        runs = db.execute(
            select(GraphUpdateRun).order_by(desc(GraphUpdateRun.id)).limit(limit)
        ).scalars().all()
        outcomes = db.execute(
            select(GraphUpdateOutcomeRecord)
            .order_by(desc(GraphUpdateOutcomeRecord.id))
            .limit(60)
        ).scalars().all()

        return {
            "runs": [
                {
                    "update_id": r.update_id,
                    "created_at": r.created_at.isoformat(),
                    "total_submitted": r.total_submitted,
                    "accepted_count": r.accepted_count,
                    "rejected_count": r.rejected_count,
                    "edges_before": r.edges_before,
                    "edges_after": r.edges_after,
                    "affected_nodes_count": r.affected_nodes_count,
                    "recomputed_nodes_count": r.recomputed_nodes_count,
                    "incremental_latency_ms": r.incremental_latency_ms,
                    "full_latency_ms": r.full_latency_ms,
                    "speedup_ratio": r.speedup_ratio,
                    "max_abs_diff_vs_full": r.max_abs_diff_vs_full,
                    "decision_flips_count": r.decision_flips_count,
                }
                for r in runs
            ],
            "recent_outcomes": [
                {
                    "edge_id": o.edge_id,
                    "src_tx_id": o.src_tx_id,
                    "dst_tx_id": o.dst_tx_id,
                    "timestep": o.timestep,
                    "source": o.source,
                    "accepted": o.accepted,
                    "status": o.status,
                    "reason": o.reason,
                }
                for o in outcomes
            ],
        }

    def reset_workspace(self) -> dict[str, Any]:
        try:
            return reset_update_workspace(self._config)
        except IncrementalDataNotReadyError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "UPDATE_INPUTS_NOT_READY", "message": str(exc)},
            ) from exc

    def get_figure_path(self, figure_name: str) -> Path:
        if figure_name not in ALLOWED_UPDATE_FIGURES:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "FIGURE_NOT_FOUND", "message": f"Unknown figure '{figure_name}'."},
            )
        fig_path = self._config.figures_dir / figure_name
        if not fig_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "FIGURE_NOT_GENERATED", "message": f"Figure '{figure_name}' not found."},
            )
        return fig_path
