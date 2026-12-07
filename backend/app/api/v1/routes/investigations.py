"""FastAPI routes for Phase 11 evidence-aware investigation queue and feedback."""

from typing import Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.deps import get_db_session, get_investigation_service
from app.schemas.investigations import (
    InvestigationCaseDetailResponse,
    InvestigationCaseListResponse,
    InvestigationHistoryResponse,
    InvestigationPrioritiseResponse,
    InvestigationReportResponse,
    InvestigationStatusResponse,
    InvestigatorFeedbackItem,
    InvestigatorFeedbackRequest,
)
from app.services.investigation_service import InvestigationService

router = APIRouter(prefix="/investigations", tags=["Investigation Queue"])


@router.get(
    "/status",
    response_model=InvestigationStatusResponse,
    summary="Check Phase 11 investigation prioritisation readiness and disclosures",
)
def read_investigations_status(
    service: InvestigationService = Depends(get_investigation_service),
) -> InvestigationStatusResponse:
    return InvestigationStatusResponse(**service.get_status())


@router.post(
    "/prioritise",
    response_model=InvestigationPrioritiseResponse,
    summary="Compute evidence-aware case priority queue and ranking evaluation",
)
def run_investigations_prioritisation(
    service: InvestigationService = Depends(get_investigation_service),
) -> InvestigationPrioritiseResponse:
    return InvestigationPrioritiseResponse(**service.run_prioritisation())


@router.get(
    "/report",
    response_model=InvestigationReportResponse,
    summary="Retrieve Phase 11 ranking evaluation and feedback experiment report",
)
def read_investigations_report(
    service: InvestigationService = Depends(get_investigation_service),
) -> InvestigationReportResponse:
    return InvestigationReportResponse(**service.get_report())


@router.get(
    "/cases",
    response_model=InvestigationCaseListResponse,
    summary="Query sorted and filtered investigation queue under capacity constraints",
)
def list_investigation_cases(
    recommended_action: str | None = Query(default=None),
    split: Literal["train", "val", "test"] | None = Query(default=None),
    min_risk: float | None = Query(default=None, ge=0.0, le=1.0),
    max_reliability: float | None = Query(default=None, ge=0.0, le=1.0),
    tx_id: int | None = Query(default=None, ge=0),
    sort_by: Literal[
        "priority_score",
        "fraud_probability",
        "lowest_reliability",
        "improvement_potential",
    ] = Query(default="priority_score"),
    capacity: int | None = Query(default=None, ge=1, le=5000),
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    service: InvestigationService = Depends(get_investigation_service),
) -> InvestigationCaseListResponse:
    return InvestigationCaseListResponse(
        **service.list_cases(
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
    )


@router.get(
    "/cases/{case_id}",
    response_model=InvestigationCaseDetailResponse,
    summary="Inspect decomposed case priority details and investigator feedback history",
)
def read_investigation_case_detail(
    case_id: str,
    db: Session = Depends(get_db_session),
    service: InvestigationService = Depends(get_investigation_service),
) -> InvestigationCaseDetailResponse:
    return InvestigationCaseDetailResponse(**service.get_case_detail(db=db, case_id=case_id))


@router.post(
    "/feedback",
    response_model=InvestigatorFeedbackItem,
    summary="Submit hypothetical investigator disposition with provenance and validation flag",
)
def submit_investigator_feedback(
    payload: InvestigatorFeedbackRequest,
    db: Session = Depends(get_db_session),
    service: InvestigationService = Depends(get_investigation_service),
) -> InvestigatorFeedbackItem:
    return InvestigatorFeedbackItem(
        **service.submit_feedback(
            db=db,
            case_id=payload.case_id,
            tx_id=payload.tx_id,
            disposition=payload.disposition,
            confidence=payload.confidence,
            analyst_id=payload.analyst_id,
            notes=payload.notes,
            is_validated=payload.is_validated,
            provenance=payload.provenance,
        )
    )


@router.get(
    "/history",
    response_model=InvestigationHistoryResponse,
    summary="Retrieve persisted investigator feedback & review audit history",
)
def read_investigation_history(
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db_session),
    service: InvestigationService = Depends(get_investigation_service),
) -> InvestigationHistoryResponse:
    return InvestigationHistoryResponse(**service.get_history(db=db, limit=limit))


@router.get(
    "/figures/{figure_name}",
    summary="Serve generated Phase 11 ranking evaluation PNG plot",
)
def read_investigation_figure(
    figure_name: str,
    service: InvestigationService = Depends(get_investigation_service),
) -> FileResponse:
    return FileResponse(path=service.get_figure_path(figure_name), media_type="image/png")
