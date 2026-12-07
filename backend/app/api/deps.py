"""Shared FastAPI route dependencies."""

from fastapi import Depends
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.services.acquisition_service import AcquisitionService
from app.services.dataset_service import DatasetService
from app.services.drift_service import DriftService
from app.services.gnn_service import GNNService
from app.services.graph_service import GraphService
from app.services.graph_update_service import GraphUpdateService
from app.services.group_service import GroupAnalysisService
from app.services.health_service import HealthService
from app.services.investigation_service import InvestigationService
from app.services.model_service import BaselineModelService
from app.services.provenance_service import ProvenanceService
from app.services.reliability_service import ReliabilityService
from app.services.system_service import SystemOpsService


def get_health_service(
    settings: Settings = Depends(get_settings),
) -> HealthService:
    """Provide HealthService instance configured with application settings."""
    return HealthService(settings=settings)


def get_dataset_service() -> DatasetService:
    """Provide DatasetService instance configured from ml_engine config."""
    return DatasetService()


def get_graph_service() -> GraphService:
    """Provide GraphService instance configured from ml_engine Phase 2 config."""
    return GraphService()


def get_baseline_model_service() -> BaselineModelService:
    """Provide BaselineModelService instance configured from ml_engine Phase 3 config."""
    return BaselineModelService()


def get_gnn_service() -> GNNService:
    """Provide GNNService instance configured from ml_engine Phase 4 config."""
    return GNNService()


def get_group_service() -> GroupAnalysisService:
    """Provide GroupAnalysisService instance configured from ml_engine Phase 5 config."""
    return GroupAnalysisService()


def get_provenance_service() -> ProvenanceService:
    """Provide ProvenanceService instance configured from ml_engine Phase 6 config."""
    return ProvenanceService()


def get_reliability_service() -> ReliabilityService:
    """Provide ReliabilityService instance configured from ml_engine Phase 7 config."""
    return ReliabilityService()


def get_acquisition_service() -> AcquisitionService:
    """Provide AcquisitionService instance configured from ml_engine Phase 8 config."""
    return AcquisitionService()


def get_graph_update_service() -> GraphUpdateService:
    """Provide GraphUpdateService instance configured from ml_engine Phase 9 config."""
    return GraphUpdateService()


def get_drift_service() -> DriftService:
    """Provide DriftService instance configured from ml_engine Phase 10 config."""
    return DriftService()


def get_investigation_service() -> InvestigationService:
    """Provide InvestigationService instance configured from ml_engine Phase 11 config."""
    return InvestigationService()


def get_system_ops_service(
    settings: Settings = Depends(get_settings),
) -> SystemOpsService:
    """Provide SystemOpsService instance for Phase 12 settings, dashboard, and dossiers."""
    return SystemOpsService(settings=settings)


DbSessionDep = Session
get_db_session = get_db

