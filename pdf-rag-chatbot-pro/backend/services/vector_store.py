from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Sequence

try:  # pragma: no cover - optional dependency
    import faiss  # type: ignore
except Exception:  # pragma: no cover - fallback
    from backend.utils import fake_faiss as faiss  # type: ignore

from backend.utils.np import np

from backend.models.schemas import ChunkMetadata

LOGGER = logging.getLogger(__name__)


@dataclass
class VectorDocument:
    chunk_id: str
    vector: np.ndarray
    text: str
    metadata: ChunkMetadata


@dataclass
class VectorStoreConfig:
    index_path: Path
    dimension: int = 384
    metadata_path: Path | None = None

    def __post_init__(self) -> None:
        if self.metadata_path is None:
            self.metadata_path = self.index_path.with_suffix(".meta.json")


@dataclass
class FaissVectorStore:
    config: VectorStoreConfig
    index: faiss.IndexFlatIP = field(init=False)
    texts: List[str] = field(default_factory=list)
    metadatas: List[ChunkMetadata] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.index = faiss.IndexFlatIP(self.config.dimension)
        if self.config.index_path.exists():
            self.load()

    @property
    def is_empty(self) -> bool:
        return self.index.ntotal == 0

    def add(self, documents: Sequence[VectorDocument]) -> None:
        if not documents:
            return
        vectors = np.stack([doc.vector for doc in documents]).astype("float32")
        normalized = faiss.normalize_L2(vectors)
        if normalized is not None:
            vectors = normalized
        self.index.add(vectors)
        self.texts.extend(doc.text for doc in documents)
        self.metadatas.extend(doc.metadata for doc in documents)
        LOGGER.info("Added %s vectors. Total=%s", len(documents), self.index.ntotal)

    def search(self, query: np.ndarray, k: int = 5) -> List[tuple[float, ChunkMetadata, str]]:
        if query.ndim == 1:
            query = np.expand_dims(query, axis=0)
        normalized = faiss.normalize_L2(query)
        if normalized is not None:
            query = normalized
        k = min(k, self.index.ntotal)
        if k == 0:
            return []
        scores, indices = self.index.search(query.astype("float32"), k)
        results: List[tuple[float, ChunkMetadata, str]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx == -1:
                continue
            metadata = self.metadatas[int(idx)]
            text = self.texts[int(idx)]
            results.append((float(score), metadata, text))
        return results

    def save(self) -> None:
        self.config.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.config.index_path))
        with self.config.metadata_path.open("w", encoding="utf-8") as handle:
            records = [
                {"metadata": metadata.dict(), "text": text}
                for metadata, text in zip(self.metadatas, self.texts)
            ]
            json.dump(records, handle, indent=2)

    def load(self) -> None:
        if not self.config.index_path.exists():
            LOGGER.info("Index path missing: %s", self.config.index_path)
            return
        self.index = faiss.read_index(str(self.config.index_path))
        if self.config.metadata_path.exists():
            with self.config.metadata_path.open("r", encoding="utf-8") as handle:
                raw_metadata = json.load(handle)
            self.metadatas = [ChunkMetadata(**item["metadata"]) for item in raw_metadata]
            self.texts = [item["text"] for item in raw_metadata]
        else:
            self.metadatas = []
            self.texts = []
        if len(self.metadatas) != self.index.ntotal:
            LOGGER.warning("Metadata count mismatch; resetting index.")
            self.index.reset()
            self.metadatas = []
            self.texts = []
        LOGGER.info("Loaded %s vectors from %s", self.index.ntotal, self.config.index_path)

    def delete_doc(self, doc_id: str) -> int:
        keep_indices = [i for i, metadata in enumerate(self.metadatas) if metadata.doc_id != doc_id]
        removed = self.index.ntotal - len(keep_indices)
        if removed <= 0:
            return 0
        new_index = faiss.IndexFlatIP(self.config.dimension)
        if keep_indices:
            vectors = self.index.reconstruct_n(0, self.index.ntotal)
            filtered_vectors = vectors[keep_indices]
            normalized = faiss.normalize_L2(filtered_vectors)
            if normalized is not None:
                filtered_vectors = normalized
            new_index.add(filtered_vectors)
        self.index = new_index
        self.texts = [self.texts[i] for i in keep_indices]
        self.metadatas = [self.metadatas[i] for i in keep_indices]
        LOGGER.info("Deleted doc %s (%s vectors)", doc_id, removed)
        return removed

    def clear(self) -> None:
        self.index.reset()
        self.texts = []
        self.metadatas = []


def ensure_store(index_dir: Path, dimension: int = 384) -> FaissVectorStore:
    index_dir.mkdir(parents=True, exist_ok=True)
    index_path = index_dir / "faiss.index"
    return FaissVectorStore(VectorStoreConfig(index_path=index_path, dimension=dimension))


__all__ = ["FaissVectorStore", "VectorDocument", "VectorStoreConfig", "ensure_store"]
