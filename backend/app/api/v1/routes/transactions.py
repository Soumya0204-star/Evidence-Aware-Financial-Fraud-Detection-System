"""Processed transaction search and filtering API routes."""

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.api.deps import get_dataset_service, get_system_ops_service
from app.schemas.datasets import TransactionSearchResponse
from app.schemas.system_ops import TransactionDossierResponse
from app.services.dataset_service import DatasetService
from app.services.system_service import SystemOpsService

router = APIRouter(prefix="/transactions", tags=["Transactions"])


@router.get(
    "",
    response_model=TransactionSearchResponse,
    summary="Search and filter cleaned transactions across chronological splits",
)
def search_transactions(
    tx_id: int | None = Query(default=None, description="Exact transaction ID"),
    split: Literal["train", "val", "test"] | None = Query(default=None),
    label: Literal["illicit", "licit", "unknown"] | None = Query(default=None),
    timestep: int | None = Query(default=None, ge=0),
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    service: DatasetService = Depends(get_dataset_service),
) -> TransactionSearchResponse:
    result = service.search_transactions(
        tx_id=tx_id,
        split=split,
        label=label,
        timestep=timestep,
        limit=limit,
        offset=offset,
    )
    return TransactionSearchResponse(**result)


@router.get(
    "/{tx_id}/dossier",
    response_model=TransactionDossierResponse,
    summary="Retrieve unified multi-phase investigation dossier for a transaction",
)
def read_transaction_dossier(
    tx_id: int,
    service: SystemOpsService = Depends(get_system_ops_service),
) -> TransactionDossierResponse:
    dossier = service.get_transaction_dossier(tx_id=tx_id)
    if not dossier.get("found"):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "code": "TRANSACTION_NOT_FOUND",
                "message": f"Transaction {tx_id} was not found in the processed dataset.",
            },
        )
    return TransactionDossierResponse(**dossier)
