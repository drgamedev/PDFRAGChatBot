from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Sequence, Tuple

LOGGER = logging.getLogger(__name__)

try:  # pragma: no cover - optional heavy dependency
    from sentence_transformers import CrossEncoder
except Exception:  # pragma: no cover - runtime optional
    CrossEncoder = None  # type: ignore


@dataclass
class RerankConfig:
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    enabled: bool = False


class Reranker:
    def __init__(self, config: RerankConfig | None = None) -> None:
        self.config = config or RerankConfig()
        self._model = None
        if self.config.enabled and CrossEncoder is not None:
            try:
                self._model = CrossEncoder(self.config.model)
            except Exception as exc:  # pragma: no cover - download errors
                LOGGER.warning("Failed to load reranker: %s", exc)
                self._model = None

    def rerank(self, query: str, candidates: Sequence[Tuple[float, object, str]]) -> List[Tuple[float, object, str]]:
        if not self.config.enabled or not candidates:
            return list(candidates)

        if self._model is None:
            LOGGER.warning("Reranker enabled but model unavailable; returning original order")
            return list(candidates)

        pairs = [[query, text] for _, _, text in candidates]
        scores = self._model.predict(pairs)
        scored = list(zip(scores, candidates))
        scored.sort(key=lambda item: float(item[0]), reverse=True)
        return [candidate for _, candidate in scored]


__all__ = ["Reranker", "RerankConfig"]
