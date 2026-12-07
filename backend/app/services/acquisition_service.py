"""Service layer for Phase 8 selective evidence acquisition and PostgreSQL history."""

from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import HTTPException, status
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.db.base import Base
from app.db.models import AcquisitionEventRecord, AcquisitionRun
from ml_engine.acquisition import (
    AcquisitionDataNotReadyError,
    AcquisitionError,
    AcquisitionStrategyName,
    FormulationName,
    Phase8Config,
    execute_interactive_acquisition,
    get_acquisition_status,
    load_acquisition_report,
    load_phase8_config,
    query_acquisition_candidates,
    reset_acquisition_workspace,
    run_phase8_acquisition_experiments,
)

ALLOWED_ACQUISITION_FIGURES = {
    "acquisition_budget_comparison.png",
    "acquisition_ablation_comparison.png",
}


class AcquisitionService:
    """Handles Phase 8 candidate ranking, budgeted simulated retrieval, benchmarks, and DB history."""

    def __init__(self, config: Phase8Config | None = None) -> None:
        self._config = config or load_phase8_config()

    def get_status(self) -> dict[str, Any]:
        return get_acquisition_status(self._config)

    def run_benchmark(self, model_key: str = "gat") -> dict[str, Any]:
        try:
            report = run_phase8_acquisition_experiments(
                config=self._config,
                model_key=model_key,
            )
        except AcquisitionDataNotReadyError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "ACQUISITION_INPUTS_NOT_READY", "message": str(exc)},
            ) from exc
        except AcquisitionError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"code": "ACQUISITION_BENCHMARK_FAILED", "message": str(exc)},
            ) from exc

        return {
            "status": "completed",
            "message": "Phase 8 selective acquisition benchmark and ablations completed.",
            "report": report,
        }

    def get_report(self) -> dict[str, Any]:
        report = load_acquisition_report(self._config)
        return {"available": report is not None, "report": report}

    def list_candidates(
        self,
        state: str | None = None,
        split: str | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> dict[str, Any]:
        return query_acquisition_candidates(
            config=self._config,
            state=state,
            split=split,
            limit=limit,
            offset=offset,
        )

    def execute_retrieval(
        self,
        db: Session,
        strategy: AcquisitionStrategyName = "selective_reliability_aware",
        budget: float = 50.0,
        formulation: FormulationName = "submodular_ratio",
        model_key: str = "gat",
    ) -> dict[str, Any]:
        try:
            res = execute_interactive_acquisition(
                config=self._config,
                strategy=strategy,
                budget=budget,
                formulation=formulation,
                model_key=model_key,
            )
        except AcquisitionDataNotReadyError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "ACQUISITION_INPUTS_NOT_READY", "message": str(exc)},
            ) from exc
        except AcquisitionError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"code": "ACQUISITION_EXECUTION_FAILED", "message": str(exc)},
            ) from exc

        run_id = f"acq_{uuid4().hex[:10]}"
        bind = db.get_bind()
        if bind is not None:
            Base.metadata.create_all(bind=bind)

        run_row = AcquisitionRun(
            run_id=run_id,
            strategy=str(res["strategy"]),
            formulation=str(res["formulation"]),
            budget=float(res["budget"]),
            requests_executed=int(res["requests_executed"]),
            verified_count=int(res["verified_count"]),
            rejected_count=int(res["rejected_count"]),
            total_cost=float(res["total_cost"]),
            cumulative_reliability_gain=float(res["cumulative_reliability_gain"]),
            touched_reliability_gain=float(res["touched_reliability_gain"]),
            hr_lr_reduction=int(res["hr_lr_reduction"]),
            before_mean_reliability=float(res["before_metrics"]["mean_reliability"]),
            after_mean_reliability=float(res["after_metrics"]["mean_reliability"]),
        )
        db.add(run_row)

        for ev in res["events"]:
            db.add(
                AcquisitionEventRecord(
                    run_id=run_id,
                    edge_id=str(ev["edge_id"]),
                    src_tx_id=int(ev["src_tx_id"]),
                    dst_tx_id=int(ev["dst_tx_id"]),
                    prior_state=str(ev["prior_state"]),
                    cost=float(ev["cost"]),
                    expected_delta_q=float(ev["expected_delta_q"]),
                    utility_per_cost=float(ev["utility_per_cost"]),
                    verified=bool(ev["verified"]),
                    verification_message=str(ev["verification_message"]),
                    selection_reason=str(ev["selection_reason"]),
                    affected_groups=str(ev.get("affected_groups", "")),
                )
            )
        db.commit()

        return {"run_id": run_id, **res}

    def get_history(self, db: Session, limit: int = 20) -> dict[str, Any]:
        bind = db.get_bind()
        if bind is not None:
            Base.metadata.create_all(bind=bind)

        runs = db.execute(
            select(AcquisitionRun).order_by(desc(AcquisitionRun.id)).limit(limit)
        ).scalars().all()
        events = db.execute(
            select(AcquisitionEventRecord)
            .order_by(desc(AcquisitionEventRecord.id))
            .limit(50)
        ).scalars().all()

        return {
            "runs": [
                {
                    "run_id": r.run_id,
                    "created_at": r.created_at.isoformat(),
                    "strategy": r.strategy,
                    "formulation": r.formulation,
                    "budget": r.budget,
                    "requests_executed": r.requests_executed,
                    "verified_count": r.verified_count,
                    "rejected_count": r.rejected_count,
                    "total_cost": r.total_cost,
                    "cumulative_reliability_gain": r.cumulative_reliability_gain,
                    "touched_reliability_gain": r.touched_reliability_gain,
                    "hr_lr_reduction": r.hr_lr_reduction,
                    "before_mean_reliability": r.before_mean_reliability,
                    "after_mean_reliability": r.after_mean_reliability,
                }
                for r in runs
            ],
            "recent_events": [
                {
                    "edge_id": e.edge_id,
                    "src_tx_id": e.src_tx_id,
                    "dst_tx_id": e.dst_tx_id,
                    "prior_state": e.prior_state,
                    "cost": e.cost,
                    "expected_delta_q": e.expected_delta_q,
                    "utility_per_cost": e.utility_per_cost,
                    "verified": e.verified,
                    "verification_message": e.verification_message,
                    "selection_reason": e.selection_reason,
                    "affected_groups": e.affected_groups,
                }
                for e in events
            ],
        }

    def reset_workspace(self) -> dict[str, Any]:
        try:
            return reset_acquisition_workspace(self._config)
        except AcquisitionDataNotReadyError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "ACQUISITION_INPUTS_NOT_READY", "message": str(exc)},
            ) from exc

    def get_figure_path(self, figure_name: str) -> Path:
        if figure_name not in ALLOWED_ACQUISITION_FIGURES:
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
