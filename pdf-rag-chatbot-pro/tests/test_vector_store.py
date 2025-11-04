from backend.utils.np import np
from pathlib import Path

from backend.models.schemas import ChunkMetadata
from backend.services.vector_store import VectorDocument, ensure_store


def test_vector_store_add_search(tmp_path: Path) -> None:
    store = ensure_store(tmp_path, dimension=6)
    doc = VectorDocument(
        chunk_id="chunk1",
        vector=np.array([1, 0, 0, 0, 0, 0], dtype=np.float32),
        text="Hello world",
        metadata=ChunkMetadata(
            chunk_id="chunk1",
            doc_id="doc1",
            page_start=1,
            page_end=1,
            token_start=0,
            token_end=10,
            ocr_used=False,
            text_preview="Hello",
        ),
    )
    store.add([doc])
    query = np.array([1, 0, 0, 0, 0, 0], dtype=np.float32)
    results = store.search(query, k=1)
    assert results
    score, metadata, text = results[0]
    assert metadata.doc_id == "doc1"
    assert text == "Hello world"
