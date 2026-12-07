"""Background job execution, status polling, and WebSocket updates API routes."""

import asyncio

from fastapi import APIRouter, Depends, Query, WebSocket, WebSocketDisconnect, status
from sqlalchemy.orm import Session

from app.api.deps import get_db_session
from app.schemas.jobs import (
    BackgroundJobItem,
    JobCatalogResponse,
    JobEnqueueRequest,
    JobListResponse,
)
from app.services.job_manager import JobManager, get_job_manager

router = APIRouter(prefix="/jobs", tags=["Background Jobs & Orchestration"])


@router.get(
    "/catalog",
    response_model=JobCatalogResponse,
    summary="List available asynchronous ML and graph pipeline jobs",
)
def read_job_catalog(
    manager: JobManager = Depends(get_job_manager),
) -> JobCatalogResponse:
    return JobCatalogResponse(jobs=manager.get_catalog())


@router.post(
    "",
    response_model=BackgroundJobItem,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Enqueue an asynchronous pipeline job for background execution",
)
def enqueue_background_job(
    request: JobEnqueueRequest,
    db: Session = Depends(get_db_session),
    manager: JobManager = Depends(get_job_manager),
) -> BackgroundJobItem:
    item = manager.enqueue_job(
        db=db,
        job_type=request.job_type,
        params=request.params,
        triggered_by=request.triggered_by,
    )
    return BackgroundJobItem(**item)


@router.get(
    "",
    response_model=JobListResponse,
    summary="List recent persisted background jobs (for polling or inspection)",
)
def list_background_jobs(
    status_filter: str | None = Query(default=None, alias="status"),
    job_type: str | None = Query(default=None),
    limit: int = Query(default=30, ge=1, le=200),
    db: Session = Depends(get_db_session),
    manager: JobManager = Depends(get_job_manager),
) -> JobListResponse:
    return JobListResponse(**manager.list_jobs(db=db, status_filter=status_filter, job_type=job_type, limit=limit))


@router.get(
    "/{job_id}",
    response_model=BackgroundJobItem,
    summary="Inspect status and summary of a single background job",
)
def read_background_job(
    job_id: str,
    db: Session = Depends(get_db_session),
    manager: JobManager = Depends(get_job_manager),
) -> BackgroundJobItem:
    return BackgroundJobItem(**manager.get_job(db=db, job_id=job_id))


@router.websocket("/ws")
async def jobs_websocket_stream(websocket: WebSocket) -> None:
    """Push real-time job lifecycle updates to connected frontend clients."""
    await websocket.accept()
    manager = get_job_manager()
    loop = asyncio.get_running_loop()
    queue = manager.subscribe(loop)
    try:
        await websocket.send_json({"event": "connected", "message": "Subscribed to background job updates."})
        while True:
            try:
                payload = await asyncio.wait_for(queue.get(), timeout=15.0)
                await websocket.send_json(payload)
            except asyncio.TimeoutError:
                await websocket.send_json({"event": "heartbeat"})
    except WebSocketDisconnect:
        pass
    finally:
        manager.unsubscribe(loop, queue)
