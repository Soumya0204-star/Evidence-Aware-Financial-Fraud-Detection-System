"""FastAPI application entrypoint and factory."""

from contextlib import asynccontextmanager
import logging
from pathlib import Path
import sys

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Ensure repository root is importable so backend services can inspect ml_engine
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.api.v1.router import api_router  # noqa: E402
from app.core.config import Settings, get_settings  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402
from app.db.base import Base  # noqa: E402
from app.db.health import check_database_health  # noqa: E402
from app.db.models import (  # noqa: E402, F401
    AcquisitionEventRecord,
    AcquisitionRun,
    BackgroundJobRecord,
    GraphUpdateOutcomeRecord,
    GraphUpdateRun,
    InvestigationFeedbackRecord,
    SystemSettingsRecord,
)
from app.models.dataset import DatasetIngestionRun  # noqa: E402, F401
from app.db.session import SessionLocal  # noqa: E402
from app.schemas.common import ErrorDetail  # noqa: E402

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup diagnostics and clean shutdown."""
    settings: Settings = getattr(app.state, "settings", None) or get_settings()
    logger.info("Starting %s v%s (%s)", settings.app_name, settings.app_version, settings.app_env)
    if settings.app_env != "test":
        with SessionLocal() as db:
            db_status = check_database_health(db)
            if db_status.connected:
                bind = db.get_bind()
                if bind is not None:
                    Base.metadata.create_all(bind=bind)
                logger.info(
                    "Database connection verified (%s, %.2f ms)",
                    db_status.dialect,
                    db_status.latency_ms or 0.0,
                )
            else:
                logger.warning(
                    "Database unreachable during startup (%s): %s",
                    db_status.dialect,
                    db_status.error,
                )
    yield
    logger.info("Shutting down %s", settings.app_name)


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    settings = custom_settings or get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Backend API for Provenance-Aware Selective Evidence Acquisition and "
            "Reliability-Bounded Financial Fraud Detection."
        ),
        lifespan=lifespan,
    )
    app.state.settings = settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
        if isinstance(exc.detail, dict) and "code" in exc.detail:
            payload = exc.detail
        else:
            payload = ErrorDetail(
                code=f"HTTP_{exc.status_code}",
                message=str(exc.detail),
            ).model_dump()
        return JSONResponse(status_code=exc.status_code, content={"error": payload})

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _: Request, exc: RequestValidationError
    ) -> JSONResponse:
        payload = ErrorDetail(
            code="VALIDATION_ERROR",
            message="Request validation failed.",
            details=str(exc.errors()),
        ).model_dump()
        return JSONResponse(status_code=422, content={"error": payload})

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled backend exception: %s", exc)
        payload = ErrorDetail(
            code="INTERNAL_SERVER_ERROR",
            message="An unexpected internal server error occurred.",
        ).model_dump()
        return JSONResponse(status_code=500, content={"error": payload})

    @app.get("/", tags=["Root"])
    def root() -> dict[str, str]:
        return {
            "service": settings.app_name,
            "version": settings.app_version,
            "health": f"{settings.api_v1_prefix}/health",
            "docs": "/docs",
        }

    app.include_router(api_router, prefix=settings.api_v1_prefix)
    return app


app = create_app()

