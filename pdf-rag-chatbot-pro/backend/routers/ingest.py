from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile

from backend.models.schemas import DeleteDocResponse, DocumentListResponse, IngestResponse
from backend.services.pipeline import RAGPipeline

router = APIRouter(tags=["documents"])

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def get_pipeline(request: Request) -> RAGPipeline:
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise RuntimeError("Pipeline not initialized")
    return pipeline


@router.post("/ingest", response_model=IngestResponse)
async def ingest_documents(
    files: List[UploadFile] = File(...),
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> IngestResponse:
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    doc_ids: List[str] = []
    total_chunks = 0
    total_tokens = 0
    ocr_used = False

    for upload in files:
        suffix = Path(upload.filename or "document.pdf").suffix or ".pdf"
        temp_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
        with temp_path.open("wb") as buffer:
            shutil.copyfileobj(upload.file, buffer)
        result = pipeline.ingest_pdf(temp_path)
        doc_ids.extend(result.doc_ids)
        total_chunks += result.chunks
        total_tokens += result.tokens
        ocr_used = ocr_used or result.ocr_used

    return IngestResponse(doc_ids=doc_ids, chunks=total_chunks, tokens=total_tokens, ocr_used=ocr_used)


@router.get("/docs", response_model=DocumentListResponse)
async def list_documents(pipeline: RAGPipeline = Depends(get_pipeline)) -> DocumentListResponse:
    return DocumentListResponse(documents=pipeline.list_documents())


@router.delete("/docs/{doc_id}", response_model=DeleteDocResponse)
async def delete_document(doc_id: str, pipeline: RAGPipeline = Depends(get_pipeline)) -> DeleteDocResponse:
    removed = pipeline.delete_document(doc_id)
    status = "deleted" if removed else "not_found"
    return DeleteDocResponse(doc_id=doc_id, status=status)
