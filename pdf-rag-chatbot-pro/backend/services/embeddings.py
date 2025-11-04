from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from typing import Iterable, List

from backend.utils.np import np

LOGGER = logging.getLogger(__name__)


@dataclass
class EmbeddingConfig:
    provider: str = os.getenv("EMBEDDINGS_PROVIDER", "openai")
    model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")


class EmbeddingProvider:
    def embed(self, texts: Iterable[str]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class OpenAIEmbeddingProvider(EmbeddingProvider):
    def __init__(self, config: EmbeddingConfig) -> None:
        from openai import OpenAI

        self._client = OpenAI()
        self._model = config.model

    def embed(self, texts: Iterable[str]) -> np.ndarray:
        vectors: List[List[float]] = []
        for text in texts:
            response = self._client.embeddings.create(model=self._model, input=text)
            vectors.append(response.data[0].embedding)
        return np.array(vectors, dtype=np.float32)


class HFEmbeddingProvider(EmbeddingProvider):
    def __init__(self, config: EmbeddingConfig) -> None:
        from sentence_transformers import SentenceTransformer

        model_name = config.model or "sentence-transformers/all-MiniLM-L6-v2"
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: Iterable[str]) -> np.ndarray:
        return np.array(self._model.encode(list(texts), normalize_embeddings=True), dtype=np.float32)


class DeterministicEmbeddingProvider(EmbeddingProvider):
    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def embed(self, texts: Iterable[str]) -> np.ndarray:
        vectors: List[List[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            repeat_times = self.dimension // len(digest) + 1
            expanded = (digest * repeat_times)[: self.dimension]
            vector = [((byte / 255.0) - 0.5) * 2 for byte in expanded]
            vectors.append(vector)
        return np.array(vectors, dtype=np.float32)


def build_embedding_provider(config: EmbeddingConfig | None = None) -> EmbeddingProvider:
    config = config or EmbeddingConfig()
    provider = config.provider.lower()

    if provider == "openai" and os.getenv("OPENAI_API_KEY"):
        LOGGER.info("Using OpenAI embeddings: %s", config.model)
        return OpenAIEmbeddingProvider(config)

    if provider in {"hf", "huggingface"}:
        LOGGER.info("Using Hugging Face embeddings: %s", config.model)
        return HFEmbeddingProvider(config)

    LOGGER.warning("Falling back to deterministic embeddings; set OPENAI_API_KEY for production.")
    return DeterministicEmbeddingProvider()


__all__ = [
    "EmbeddingConfig",
    "EmbeddingProvider",
    "OpenAIEmbeddingProvider",
    "HFEmbeddingProvider",
    "DeterministicEmbeddingProvider",
    "build_embedding_provider",
]
