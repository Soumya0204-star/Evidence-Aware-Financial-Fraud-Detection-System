"""Service layer handling health diagnostics and system architecture metadata."""

from datetime import datetime, timezone
import logging

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.health import check_database_health
from app.schemas.health import (
    DatabaseHealthSchema,
    HealthCheckResponse,
    LivenessResponse,
    MLEngineBoundarySchema,
    ModuleStatusItem,
    SystemOverviewResponse,
)

logger = logging.getLogger(__name__)


def _read_ml_engine_boundary() -> MLEngineBoundarySchema:
    """Inspect the separate ml_engine package without loading any ML models."""
    try:
        from ml_engine import get_engine_metadata

        meta = get_engine_metadata()
        return MLEngineBoundarySchema(
            available=True,
            package=str(meta.get("package", "ml_engine")),
            version=str(meta.get("version", "0.1.0")),
            phase=str(meta.get("phase", "phase_0_scaffold")),
            models_initialized=bool(meta.get("models_initialized", False)),
            submodules=[str(item) for item in meta.get("submodules", [])],
        )
    except Exception as exc:
        logger.warning("ML engine boundary metadata unavailable: %s", exc)
        return MLEngineBoundarySchema(available=False, models_initialized=False)


PLANNED_MODULES: tuple[ModuleStatusItem, ...] = (
    ModuleStatusItem(
        key="overview",
        name="Overview Dashboard",
        route="/",
        target_phase="Phase 0 / Phase 12",
        status="active",
        description="Unified cross-phase metrics, PostgreSQL telemetry, and module readiness.",
    ),
    ModuleStatusItem(
        key="dataset-management",
        name="Dataset Management",
        route="/dataset-management",
        target_phase="Phase 1",
        status="active",
        description="Raw Elliptic CSV inspection, schema/leakage validation, and data dictionary.",
    ),
    ModuleStatusItem(
        key="transactions",
        name="Transaction Investigation",
        route="/transactions",
        target_phase="Phase 1 / Phase 12",
        status="active",
        description="Search cleaned transactions and inspect unified multi-phase risk/reliability dossiers.",
    ),
    ModuleStatusItem(
        key="graph-explorer",
        name="Graph Explorer",
        route="/graph-explorer",
        target_phase="Phase 2",
        status="active",
        description="Temporal transaction graph construction and interactive Cytoscape.js exploration.",
    ),
    ModuleStatusItem(
        key="fraud-detection",
        name="Fraud Detection",
        route="/fraud-detection",
        target_phase="Phase 4",
        status="active",
        description="GraphSAGE & GAT GNN risk scoring with local neighborhood explanations.",
    ),
    ModuleStatusItem(
        key="suspicious-groups",
        name="Suspicious Groups",
        route="/suspicious-groups",
        target_phase="Phase 5",
        status="active",
        description="Connected component and coordinated cluster analysis without assuming guilt by association.",
    ),
    ModuleStatusItem(
        key="provenance",
        name="Provenance & Observability",
        route="/provenance",
        target_phase="Phase 6",
        status="active",
        description="Simulated observability states (Observed, Missing, Delayed, Unverified) across graph edges.",
    ),
    ModuleStatusItem(
        key="evidence-reliability",
        name="Evidence Reliability",
        route="/evidence-reliability",
        target_phase="Phase 7",
        status="active",
        description="Calibration, prediction stability, coverage, and missing-edge sensitivity.",
    ),
    ModuleStatusItem(
        key="evidence-acquisition",
        name="Selective Evidence Acquisition",
        route="/evidence-acquisition",
        target_phase="Phase 8",
        status="active",
        description="Budget-constrained selective evidence retrieval (argmax E[ΔQ(a)] / C(a)).",
    ),
    ModuleStatusItem(
        key="graph-updates",
        name="Incremental Graph Updates",
        route="/graph-updates",
        target_phase="Phase 9",
        status="active",
        description="Format/provenance verification and localized incremental graph recomputation.",
    ),
    ModuleStatusItem(
        key="drift-monitoring",
        name="Drift & Cold-Start",
        route="/drift-monitoring",
        target_phase="Phase 10",
        status="active",
        description="Temporal distribution shift tracking and cold-start account evaluation.",
    ),
    ModuleStatusItem(
        key="investigation-queue",
        name="Investigation Queue",
        route="/investigation-queue",
        target_phase="Phase 11",
        status="active",
        description="Evidence-aware case ranking and validated hypothetical feedback experiments.",
    ),
    ModuleStatusItem(
        key="model-evaluation",
        name="Model Evaluation",
        route="/model-evaluation",
        target_phase="Phase 3 / Phase 10",
        status="active",
        description="Chronological benchmarks (PR-AUC, ROC-AUC, F1, calibration, baselines).",
    ),
    ModuleStatusItem(
        key="system-settings",
        name="Settings & Job Monitoring",
        route="/system-settings",
        target_phase="Phase 12",
        status="active",
        description="Asynchronous background pipeline orchestration, WebSocket job stream, and PostgreSQL settings.",
    ),
)


class HealthService:
    """Coordinates backend, database, and ML-boundary health diagnostics."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def get_liveness(self) -> LivenessResponse:
        return LivenessResponse(
            status="ok",
            service=self._settings.app_name,
            version=self._settings.app_version,
            timestamp=datetime.now(timezone.utc),
        )

    def get_health(self, db: Session) -> HealthCheckResponse:
        db_result = check_database_health(db)
        db_schema = DatabaseHealthSchema(
            connected=db_result.connected,
            dialect=db_result.dialect,
            latency_ms=db_result.latency_ms,
            server_version=db_result.server_version,
            error=db_result.error,
        )
        ml_boundary = _read_ml_engine_boundary()
        overall_status = "healthy" if db_schema.connected else "degraded"

        return HealthCheckResponse(
            status=overall_status,
            service=self._settings.app_name,
            environment=self._settings.app_env,
            version=self._settings.app_version,
            timestamp=datetime.now(timezone.utc),
            database=db_schema,
            ml_engine=ml_boundary,
        )

    def get_system_overview(self, db: Session) -> SystemOverviewResponse:
        health = self.get_health(db)
        return SystemOverviewResponse(
            health=health,
            database_target=self._settings.masked_database_url,
            cors_origins=self._settings.cors_origins_list,
            modules=list(PLANNED_MODULES),
        )

