from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from backend.models.schemas import ChatRequest, ChatResponse
from backend.services.pipeline import RAGPipeline

router = APIRouter(prefix="/chat", tags=["chat"])


def get_pipeline(request: Request) -> RAGPipeline:
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise RuntimeError("Pipeline not initialized")
    return pipeline


@router.post("", response_model=ChatResponse)
async def chat(request_body: ChatRequest, pipeline: RAGPipeline = Depends(get_pipeline)) -> ChatResponse:
    return pipeline.answer_question(request_body)
