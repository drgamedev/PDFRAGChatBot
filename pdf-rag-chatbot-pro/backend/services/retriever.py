from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Tuple

from backend.utils.np import np

from backend.models.schemas import ChunkMetadata
from backend.services.embeddings import EmbeddingProvider, build_embedding_provider
from backend.services.reranker import Reranker, RerankConfig
from backend.services.vector_store import FaissVectorStore

LOGGER = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    score: float
    metadata: ChunkMetadata
    text: str


class Retriever:
    def __init__(
        self,
        store: FaissVectorStore,
        embedding_provider: EmbeddingProvider | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.store = store
        self.embedding_provider = embedding_provider or build_embedding_provider()
        self.reranker = reranker or Reranker(RerankConfig(enabled=False))

    def embed_query(self, query: str) -> np.ndarray:
        return self.embedding_provider.embed([query])[0]

    def retrieve(self, query: str, k: int = 5, rerank: bool | None = None) -> List[RetrievalResult]:
        if self.store.is_empty:
            return []
        vector = self.embed_query(query)
        results = self.store.search(vector, k=k)
        tuples: List[Tuple[float, ChunkMetadata, str]] = list(results)
        use_rerank = self.reranker.config.enabled if rerank is None else rerank
        reranked = self.reranker.rerank(query, tuples) if use_rerank else tuples
        return [RetrievalResult(score=score, metadata=meta, text=text) for score, meta, text in reranked]


__all__ = ["Retriever", "RetrievalResult"]
