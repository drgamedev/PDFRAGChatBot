from __future__ import annotations

from datetime import datetime
from typing import List, Literal, Optional, Sequence

from pydantic import BaseModel, Field, HttpUrl, conint


class DocumentMetadata(BaseModel):
    doc_id: str
    name: str
    size_bytes: int
    pages: int
    tags: List[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class ChunkMetadata(BaseModel):
    chunk_id: str
    doc_id: str
    page_start: conint(ge=1)  # type: ignore[valid-type]
    page_end: conint(ge=1)  # type: ignore[valid-type]
    token_start: int
    token_end: int
    ocr_used: bool = False
    text_preview: str = ""
    redacted: bool = False


class IngestResponse(BaseModel):
    doc_ids: List[str]
    chunks: int
    tokens: int
    ocr_used: bool


class DeleteDocResponse(BaseModel):
    doc_id: str
    status: Literal["deleted", "not_found"]


class ChatRequest(BaseModel):
    question: str
    mode: Literal["concise", "steps", "quote-and-explain"] = "concise"
    model: Optional[str] = None
    k: conint(ge=1, le=10) = 5  # type: ignore[valid-type]
    rerank: bool = False
    temperature: float = Field(0.1, ge=0.0, le=1.0)


class Citation(BaseModel):
    doc_id: str
    doc_name: str
    page: int
    text: str


class ChatResponse(BaseModel):
    answer: str
    citations: List[Citation]
    quotes: List[str]
    latency_ms: int


class FeedbackRequest(BaseModel):
    question: str
    answer: str
    helpful: bool
    notes: Optional[str] = None


class FeedbackRecord(FeedbackRequest):
    id: str
    created_at: datetime
    citations: Sequence[Citation] = ()


class StatsResponse(BaseModel):
    requests_last_7d: int
    avg_latency_ms: float
    top_queries: List[str]
    top_docs: List[str]


class EvalTask(BaseModel):
    question: str
    expected: str
    doc_refs: List[str]


class EvalReport(BaseModel):
    timestamp: datetime
    helpfulness: float
    citation_correctness: float
    groundedness: float
    evaluations: List[dict]


class MaintenanceLog(BaseModel):
    timestamp: datetime
    message: str
    level: Literal["INFO", "WARN", "ERROR"] = "INFO"
    details: Optional[str] = None


class DocumentListResponse(BaseModel):
    documents: List[DocumentMetadata]


class IngestJobStatus(BaseModel):
    doc_id: str
    status: Literal["pending", "processing", "ready", "failed"]
    updated_at: datetime
    message: Optional[str] = None


class SourceLink(BaseModel):
    label: str
    url: HttpUrl
