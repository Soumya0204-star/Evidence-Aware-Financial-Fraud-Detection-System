"""Service layer bridging FastAPI endpoints with ml_engine.data_ingestion."""

import logging
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models.dataset import DatasetIngestionRun
from ml_engine.data_ingestion import (
    DatasetNotFoundError,
    DatasetValidationError,
    Phase1Config,
    TemporalLeakageError,
    get_dataset_status,
    load_phase1_config,
    load_saved_audit_report,
    load_saved_data_dictionary,
    query_processed_transactions,
    run_phase1_pipeline,
)

logger = logging.getLogger(__name__)

ALLOWED_FIGURE_NAMES = {
    "class_distribution.png",
    "missing_values_summary.png",
    "timestep_distribution.png",
}


class DatasetService:
    """Handles dataset status inspection, ingestion runs, audit reads, and queries."""

    def __init__(self, config: Phase1Config | None = None) -> None:
        self._config = config or load_phase1_config()

    @property
    def config(self) -> Phase1Config:
        return self._config

    def get_status(self) -> dict[str, Any]:
        return get_dataset_status(self._config)

    def _record_ingestion_run(
        self,
        db: Session | None,
        run_status: str,
        audit: dict[str, Any] | None = None,
        error_message: str | None = None,
    ) -> None:
        if db is None:
            return
        try:
            summary = (audit or {}).get("summary_metrics", {})
            record = DatasetIngestionRun(
                dataset_name="Elliptic Bitcoin Transaction Dataset",
                status=run_status,
                clean_transactions=summary.get("clean_transactions"),
                clean_edges=summary.get("clean_edges"),
                illicit_count=summary.get("illicit_count"),
                licit_count=summary.get("licit_count"),
                unknown_count=summary.get("unknown_count"),
                error_message=error_message,
            )
            db.add(record)
            db.commit()
        except SQLAlchemyError as exc:
            db.rollback()
            logger.warning("Skipping DB ingestion log (database unavailable): %s", exc)

    def run_ingestion(self, db: Session | None = None) -> dict[str, Any]:
        try:
            audit = run_phase1_pipeline(self._config)
        except DatasetNotFoundError as exc:
            self._record_ingestion_run(db, "missing_files", error_message=str(exc))
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "code": "RAW_DATASET_NOT_FOUND",
                    "message": str(exc),
                },
            ) from exc
        except (DatasetValidationError, TemporalLeakageError) as exc:
            self._record_ingestion_run(db, "validation_failed", error_message=str(exc))
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={
                    "code": "DATASET_VALIDATION_FAILED",
                    "message": str(exc),
                },
            ) from exc

        self._record_ingestion_run(db, "completed", audit=audit)
        return {
            "status": "completed",
            "message": "Phase 1 ingestion, validation, preprocessing, and audit completed.",
            "audit": audit,
        }

    def get_audit_report(self) -> dict[str, Any]:
        audit = load_saved_audit_report(self._config)
        return {"available": audit is not None, "audit": audit}

    def get_data_dictionary(self) -> dict[str, Any]:
        dictionary = load_saved_data_dictionary(self._config)
        return {"available": dictionary is not None, "dictionary": dictionary}

    def get_figure_path(self, figure_name: str) -> Path:
        if figure_name not in ALLOWED_FIGURE_NAMES:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "code": "FIGURE_NOT_FOUND",
                    "message": f"Unknown audit figure '{figure_name}'.",
                },
            )
        fig_path = self._config.figures_dir / figure_name
        if not fig_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "code": "FIGURE_NOT_GENERATED",
                    "message": "Audit figure has not been generated yet. Run ingestion first.",
                },
            )
        return fig_path

    def search_transactions(
        self,
        tx_id: int | None = None,
        split: str | None = None,
        label: str | None = None,
        timestep: int | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        return query_processed_transactions(
            config=self._config,
            tx_id=tx_id,
            split=split,
            label=label,
            timestep=timestep,
            limit=limit,
            offset=offset,
        )
