from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List


@dataclass
class Chunk:
    text: str
    page_start: int
    page_end: int
    token_start: int
    token_end: int


def estimate_tokens(text: str) -> int:
    # Rough heuristic using word count * 1.3
    words = text.split()
    return max(1, int(len(words) * 1.3))


def _chunk_text(text: str, target_tokens: int, overlap_ratio: float) -> List[str]:
    words = text.split()
    step = max(1, int(target_tokens * (1 - overlap_ratio)))
    start = 0
    chunks: List[str] = []
    while start < len(words):
        end = min(len(words), start + target_tokens)
        chunk_words = words[start:end]
        if not chunk_words:
            break
        chunks.append(" ".join(chunk_words))
        if end == len(words):
            break
        start += step
    return chunks


def chunk_pages(pages: Iterable[tuple[int, str]], target_tokens: int = 1000, overlap_ratio: float = 0.12) -> List[Chunk]:
    chunks: List[Chunk] = []
    token_cursor = 0

    for page_number, text in pages:
        if not text.strip():
            continue
        page_chunks = _chunk_text(text, target_tokens, overlap_ratio)
        for chunk_text in page_chunks:
            tokens = estimate_tokens(chunk_text)
            chunk = Chunk(
                text=chunk_text,
                page_start=page_number,
                page_end=page_number,
                token_start=token_cursor,
                token_end=token_cursor + tokens,
            )
            chunks.append(chunk)
            token_cursor += max(1, int(tokens * (1 - overlap_ratio)))

    return chunks


__all__ = ["Chunk", "chunk_pages", "estimate_tokens"]
