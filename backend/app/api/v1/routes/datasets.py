"""Dataset ingestion, schema inspection, audit, and data dictionary API routes."""

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.deps import get_dataset_service, get_db_session
from app.schemas.datasets import (
    DataDictionaryResponse,
    DatasetAuditResponse,
    DatasetStatusResponse,
    IngestionTriggerResponse,
)
from app.services.dataset_service import DatasetService

router = APIRouter(prefix="/datasets", tags=["Datasets & Preprocessing"])


@router.get(
    "/status",
    response_model=DatasetStatusResponse,
    summary="Check raw Elliptic files and processed artifact availability",
)
def read_dataset_status(
    service: DatasetService = Depends(get_dataset_service),
) -> DatasetStatusResponse:
    return DatasetStatusResponse(**service.get_status())


@router.post(
    "/ingest",
    response_model=IngestionTriggerResponse,
    summary="Run Phase 1 dataset ingestion, validation, preprocessing, and audit",
)
def trigger_dataset_ingestion(
    db: Session = Depends(get_db_session),
    service: DatasetService = Depends(get_dataset_service),
) -> IngestionTriggerResponse:
    return IngestionTriggerResponse(**service.run_ingestion(db=db))


@router.get(
    "/audit",
    response_model=DatasetAuditResponse,
    summary="Retrieve the latest persisted dataset audit report",
)
def read_dataset_audit(
    service: DatasetService = Depends(get_dataset_service),
) -> DatasetAuditResponse:
    return DatasetAuditResponse(**service.get_audit_report())


@router.get(
    "/dictionary",
    response_model=DataDictionaryResponse,
    summary="Retrieve the authoritative dataset data dictionary",
)
def read_data_dictionary(
    service: DatasetService = Depends(get_dataset_service),
) -> DataDictionaryResponse:
    return DataDictionaryResponse(**service.get_data_dictionary())


@router.get(
    "/figures/{figure_name}",
    summary="Serve generated Phase 1 PNG audit visualizations",
)
def read_dataset_figure(
    figure_name: str,
    service: DatasetService = Depends(get_dataset_service),
) -> FileResponse:
    fig_path = service.get_figure_path(figure_name)
    return FileResponse(path=fig_path, media_type="image/png")
