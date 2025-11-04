from __future__ import annotations

import os
from datetime import datetime
from typing import List

from fastapi import APIRouter, Depends, Header, HTTPException, Request

from backend.models.schemas import FeedbackRecord, FeedbackRequest, StatsResponse
from backend.services.pipeline import RAGPipeline

router = APIRouter(prefix="/admin", tags=["admin"])

ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "change-me")


def get_pipeline(request: Request) -> RAGPipeline:
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise RuntimeError("Pipeline not initialized")
    return pipeline


def get_feedback_store(request: Request) -> List[dict]:
    store = getattr(request.app.state, "feedback_store", None)
    if store is None:
        store = []
        request.app.state.feedback_store = store
    return store


def verify_admin(x_admin_token: str = Header(...)) -> None:
    if x_admin_token != ADMIN_PASSWORD:
        raise HTTPException(status_code=401, detail="Invalid admin token")


@router.get("/stats", response_model=StatsResponse, dependencies=[Depends(verify_admin)])
async def get_stats(pipeline: RAGPipeline = Depends(get_pipeline)) -> StatsResponse:
    data = pipeline.get_stats()
    return StatsResponse(**data)


@router.post("/feedback", dependencies=[Depends(verify_admin)])
async def submit_feedback(
    payload: FeedbackRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
    store: List[dict] = Depends(get_feedback_store),
) -> FeedbackRecord:
    record = FeedbackRecord(
        id=datetime.utcnow().strftime("%Y%m%d%H%M%S%f"),
        created_at=datetime.utcnow(),
        citations=[],
        **payload.dict(),
    )
    store.append(record.dict())
    return record


@router.get("/feedback", dependencies=[Depends(verify_admin)])
async def list_feedback(store: List[dict] = Depends(get_feedback_store)) -> List[FeedbackRecord]:
    return [FeedbackRecord(**item) for item in store]
