"""Service layer for Phase 11 investigation queue and PostgreSQL feedback persistence."""

from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import HTTPException, status
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.db.base import Base
from app.db.models import InvestigationFeedbackRecord
from ml_engine.investigations import (
    InvestigationDataNotReadyError,
    InvestigationError,
    Phase11Config,
    get_investigation_case_detail,
    get_investigations_status,
    load_investigations_report,
    load_phase11_config,
    query_investigation_cases,
    run_phase11_prioritisation_pipeline,
)

ALLOWED_INVESTIGATION_FIGURES = {"investigation_ranking_comparison.png"}


class InvestigationService:
    """Handles case ranking, queue queries, hypothetical feedback, and PostgreSQL history."""

    def __init__(self, config: Phase11Config | None = None) -> None:
        self._config = config or load_phase11_config()

    def get_status(self) -> dict[str, Any]:
        return get_investigations_status(self._config)

    def run_prioritisation(self) -> dict[str, Any]:
        try:
            report = run_phase11_prioritisation_pipeline(self._config)
        except InvestigationDataNotReadyError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "INVESTIGATION_INPUTS_NOT_READY", "message": str(exc)},
            ) from exc
        except InvestigationError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"code": "INVESTIGATION_RANKING_FAILED", "message": str(exc)},
            ) from exc

        return {
            "status": "completed",
            "message": "Phase 11 evidence-aware investigation queue and ranking benchmark completed.",
            "report": report,
        }

    def get_report(self) -> dict[str, Any]:
        report = load_investigations_report(self._config)
        return {"available": report is not None, "report": report}

    def list_cases(
        self,
        recommended_action: str | None = None,
        split: str | None = None,
        min_risk: float | None = None,
        max_reliability: float | None = None,
        tx_id: int | None = None,
        sort_by: str = "priority_score",
        capacity: int | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> dict[str, Any]:
        return query_investigation_cases(
            config=self._config,
            recommended_action=recommended_action,
            split=split,
            min_risk=min_risk,
            max_reliability=max_reliability,
            tx_id=tx_id,
            sort_by=sort_by,
            capacity=capacity,
            limit=limit,
            offset=offset,
        )

    def get_case_detail(self, db: Session, case_id: str) -> dict[str, Any]:
        try:
            detail = get_investigation_case_detail(config=self._config, case_id=case_id)
        except InvestigationDataNotReadyError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "INVESTIGATIONS_NOT_READY", "message": str(exc)},
            ) from exc
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "CASE_NOT_FOUND", "message": str(exc)},
            ) from exc

        bind = db.get_bind()
        if bind is not None:
            Base.metadata.create_all(bind=bind)

        rows = db.execute(
            select(InvestigationFeedbackRecord)
            .where(InvestigationFeedbackRecord.case_id == case_id)
            .order_by(desc(InvestigationFeedbackRecord.id))
        ).scalars().all()

        detail["feedback_history"] = [
            {
                "feedback_id": r.feedback_id,
                "created_at": r.created_at.isoformat(),
                "case_id": r.case_id,
                "tx_id": r.tx_id,
                "disposition": r.disposition,
                "confidence": r.confidence,
                "analyst_id": r.analyst_id,
                "notes": r.notes,
                "is_validated": r.is_validated,
                "provenance": r.provenance,
                "is_simulated": r.is_simulated,
            }
            for r in rows
        ]
        return detail

    def submit_feedback(
        self,
        db: Session,
        case_id: str,
        tx_id: int,
        disposition: str,
        confidence: float,
        analyst_id: str,
        notes: str,
        is_validated: bool,
        provenance: str,
    ) -> dict[str, Any]:
        bind = db.get_bind()
        if bind is not None:
            Base.metadata.create_all(bind=bind)

        fb_id = f"fb_{uuid4().hex[:10]}"
        rec = InvestigationFeedbackRecord(
            feedback_id=fb_id,
            case_id=case_id,
            tx_id=int(tx_id),
            disposition=disposition,
            confidence=float(confidence),
            analyst_id=analyst_id.strip() or "analyst_sim_01",
            notes=notes.strip(),
            is_validated=bool(is_validated),
            provenance=provenance.strip() or "simulated_analyst_review_ui",
            is_simulated=True,
        )
        db.add(rec)
        db.commit()
        db.refresh(rec)

        return {
            "feedback_id": rec.feedback_id,
            "created_at": rec.created_at.isoformat(),
            "case_id": rec.case_id,
            "tx_id": rec.tx_id,
            "disposition": rec.disposition,
            "confidence": rec.confidence,
            "analyst_id": rec.analyst_id,
            "notes": rec.notes,
            "is_validated": rec.is_validated,
            "provenance": rec.provenance,
            "is_simulated": rec.is_simulated,
        }

    def get_history(self, db: Session, limit: int = 50) -> dict[str, Any]:
        bind = db.get_bind()
        if bind is not None:
            Base.metadata.create_all(bind=bind)

        rows = db.execute(
            select(InvestigationFeedbackRecord)
            .order_by(desc(InvestigationFeedbackRecord.id))
            .limit(limit)
        ).scalars().all()
        items = [
            {
                "feedback_id": r.feedback_id,
                "created_at": r.created_at.isoformat(),
                "case_id": r.case_id,
                "tx_id": r.tx_id,
                "disposition": r.disposition,
                "confidence": r.confidence,
                "analyst_id": r.analyst_id,
                "notes": r.notes,
                "is_validated": r.is_validated,
                "provenance": r.provenance,
                "is_simulated": r.is_simulated,
            }
            for r in rows
        ]
        val_count = sum(1 for r in items if r["is_validated"])
        return {"total_feedback": len(items), "validated_count": val_count, "items": items}

    def get_figure_path(self, figure_name: str) -> Path:
        if figure_name not in ALLOWED_INVESTIGATION_FIGURES:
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
