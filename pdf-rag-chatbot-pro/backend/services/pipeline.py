from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence

from backend.utils.np import np

from backend.models.schemas import (
    ChatRequest,
    ChatResponse,
    Citation,
    DocumentMetadata,
    IngestResponse,
    ChunkMetadata,
)
from backend.services.chunker import chunk_pages
from backend.services.embeddings import EmbeddingProvider, build_embedding_provider
from backend.services.guardrails import Guardrails, GuardrailConfig
from backend.services.llm import LLMProvider, build_llm_provider
from backend.services.pdf_loader import extract_text
from backend.services.pii_redactor import PIIRedactor
from backend.services.retriever import RetrievalResult, Retriever
from backend.services.reranker import Reranker, RerankConfig
from backend.services.vector_store import FaissVectorStore, VectorDocument, ensure_store

LOGGER = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    data_dir: Path = Path("data")
    index_dir: Path = Path("data/indices")
    metadata_path: Path = Path("data/indices/metadata.json")
    citation_required: bool = True
    rerank_enabled: bool = False


@dataclass
class PipelineStats:
    total_requests: int = 0
    latencies: List[float] = field(default_factory=list)
    questions: List[str] = field(default_factory=list)
    docs_used: Dict[str, int] = field(default_factory=dict)


class RAGPipeline:
    def __init__(
        self,
        config: PipelineConfig | None = None,
        store: FaissVectorStore | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        llm: LLMProvider | None = None,
        guardrails: Guardrails | None = None,
        redactor: PIIRedactor | None = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.store = store or ensure_store(self.config.index_dir)
        self.embedding_provider = embedding_provider or build_embedding_provider()
        self.llm = llm or build_llm_provider()
        guardrail_config = GuardrailConfig(require_citations=self.config.citation_required)
        self.guardrails = guardrails or Guardrails(guardrail_config)
        self.redactor = redactor or PIIRedactor()
        reranker = Reranker(RerankConfig(enabled=self.config.rerank_enabled))
        self.retriever = Retriever(self.store, embedding_provider=self.embedding_provider, reranker=reranker)
        self.stats = PipelineStats()
        self.metadata: Dict[str, DocumentMetadata] = {}
        self._load_metadata()

    def _load_metadata(self) -> None:
        if self.config.metadata_path.exists():
            with self.config.metadata_path.open("r", encoding="utf-8") as handle:
                raw = json.load(handle)
            self.metadata = {item["doc_id"]: DocumentMetadata(**item) for item in raw}

    def _persist_metadata(self) -> None:
        self.config.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with self.config.metadata_path.open("w", encoding="utf-8") as handle:
            json.dump([meta.dict() for meta in self.metadata.values()], handle, indent=2, default=str)

    def ingest_pdf(self, pdf_path: Path, tags: Sequence[str] | None = None) -> IngestResponse:
        tags = list(tags or [])
        pages, ocr_used = extract_text(pdf_path)
        doc_id = uuid.uuid4().hex
        chunks = chunk_pages([(page.page_number, page.text) for page in pages])
        processed_texts: List[str] = []
        redactions = 0
        for chunk in chunks:
            text = chunk.text
            if self.redactor.config.enabled:
                redacted = self.redactor.redact(text)
                if redacted != text:
                    redactions += 1
                text = redacted
            processed_texts.append(text)

        if processed_texts:
            vectors = self.embedding_provider.embed(processed_texts)
        else:
            vectors = np.zeros((0, getattr(self.embedding_provider, "dimension", 384)), dtype=np.float32)

        documents: List[VectorDocument] = []
        for chunk, vector, text in zip(chunks, vectors, processed_texts):
            chunk_id = uuid.uuid4().hex
            metadata = {
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "token_start": chunk.token_start,
                "token_end": chunk.token_end,
                "ocr_used": False,
                "text_preview": text[:120],
                "redacted": text != chunk.text,
            }
            documents.append(
                VectorDocument(
                    chunk_id=chunk_id,
                    vector=np.array(vector, dtype=np.float32),
                    text=text,
                    metadata=ChunkMetadata(**metadata),
                )
            )
        if documents:
            self.store.add(documents)
            self.store.save()

        metadata = DocumentMetadata(
            doc_id=doc_id,
            name=pdf_path.name,
            size_bytes=pdf_path.stat().st_size,
            pages=len(pages),
            tags=list(tags),
        )
        self.metadata[doc_id] = metadata
        self._persist_metadata()

        total_tokens = sum(chunk.token_end - chunk.token_start for chunk in chunks)
        response = IngestResponse(doc_ids=[doc_id], chunks=len(chunks), tokens=total_tokens, ocr_used=ocr_used)
        if redactions:
            LOGGER.info("Redacted %s chunks while ingesting %s", redactions, pdf_path.name)
        return response

    def list_documents(self) -> List[DocumentMetadata]:
        return list(self.metadata.values())

    def delete_document(self, doc_id: str) -> bool:
        removed = self.store.delete_doc(doc_id)
        if removed:
            self.store.save()
            self.metadata.pop(doc_id, None)
            self._persist_metadata()
            return True
        return False

    def _format_context(self, results: Sequence[RetrievalResult]) -> str:
        formatted = []
        for result in results:
            citation = f"{result.metadata.doc_id}:{result.metadata.page_start}"
            snippet = result.text.replace("\n", " ")
            formatted.append(f"[{citation}] {snippet}")
        return "\n".join(formatted)

    def _build_citations(self, results: Sequence[RetrievalResult]) -> List[Citation]:
        citations: List[Citation] = []
        for result in results:
            doc_meta = self.metadata.get(result.metadata.doc_id)
            if not doc_meta:
                continue
            citations.append(
                Citation(
                    doc_id=result.metadata.doc_id,
                    doc_name=doc_meta.name,
                    page=result.metadata.page_start,
                    text=result.text[:160],
                )
            )
        return citations

    def answer_question(self, request: ChatRequest) -> ChatResponse:
        if not self.guardrails.is_query_allowed(request.question):
            return ChatResponse(
                answer="I don’t have that in the provided documents.",
                citations=[],
                quotes=[],
                latency_ms=0,
            )

        start_time = time.time()
        results = self.retriever.retrieve(request.question, k=request.k, rerank=request.rerank)
        citations = self._build_citations(results)
        context = self._format_context(results)
        answer = self.llm.generate(
            question=request.question,
            context=context,
            mode=request.mode,
            citations=citations,
            temperature=request.temperature,
        )
        answer = self.guardrails.enforce_answer(answer, citations)
        if self.redactor.config.enabled:
            answer = self.redactor.redact(answer)
        quotes = [citation.text for citation in citations[:3]]
        latency_ms = int((time.time() - start_time) * 1000)
        self._record_stats(request.question, citations, latency_ms)
        return ChatResponse(answer=answer, citations=citations, quotes=quotes, latency_ms=latency_ms)

    def _record_stats(self, question: str, citations: Sequence[Citation], latency_ms: int) -> None:
        self.stats.total_requests += 1
        self.stats.latencies.append(latency_ms)
        self.stats.questions.append(question)
        for citation in citations:
            self.stats.docs_used[citation.doc_name] = self.stats.docs_used.get(citation.doc_name, 0) + 1

    def get_stats(self) -> Dict[str, object]:
        if not self.stats.latencies:
            avg_latency = 0.0
        else:
            avg_latency = sum(self.stats.latencies) / len(self.stats.latencies)
        return {
            "requests_last_7d": self.stats.total_requests,
            "avg_latency_ms": avg_latency,
            "top_queries": self.stats.questions[-5:],
            "top_docs": sorted(self.stats.docs_used, key=self.stats.docs_used.get, reverse=True)[:5],
        }


__all__ = ["RAGPipeline", "PipelineConfig"]
