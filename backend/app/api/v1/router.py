"""Top-level API v1 router."""

from fastapi import APIRouter

from app.api.v1.routes.acquisition import router as acquisition_router
from app.api.v1.routes.datasets import router as datasets_router
from app.api.v1.routes.drift import router as drift_router
from app.api.v1.routes.gnn import router as gnn_router
from app.api.v1.routes.graph import router as graph_router
from app.api.v1.routes.graph_updates import router as graph_updates_router
from app.api.v1.routes.groups import router as groups_router
from app.api.v1.routes.health import router as health_router
from app.api.v1.routes.investigations import router as investigations_router
from app.api.v1.routes.jobs import router as jobs_router
from app.api.v1.routes.models import router as models_router
from app.api.v1.routes.provenance import router as provenance_router
from app.api.v1.routes.reliability import router as reliability_router
from app.api.v1.routes.system import router as system_router
from app.api.v1.routes.transactions import router as transactions_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(system_router)
api_router.include_router(jobs_router)
api_router.include_router(datasets_router)
api_router.include_router(graph_router)
api_router.include_router(models_router)
api_router.include_router(gnn_router)
api_router.include_router(groups_router)
api_router.include_router(provenance_router)
api_router.include_router(reliability_router)
api_router.include_router(acquisition_router)
api_router.include_router(graph_updates_router)
api_router.include_router(drift_router)
api_router.include_router(investigations_router)
api_router.include_router(transactions_router)

