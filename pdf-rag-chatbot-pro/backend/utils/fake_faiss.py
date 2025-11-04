from __future__ import annotations

import json
from pathlib import Path
from typing import List

from backend.utils.np import np

IS_FAKE = True


def _normalize(vector: List[float]) -> List[float]:
    norm = sum(x * x for x in vector) ** 0.5
    if norm == 0:
        return vector
    return [x / norm for x in vector]


class IndexFlatIP:
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.vectors: List[List[float]] = []

    @property
    def ntotal(self) -> int:
        return len(self.vectors)

    def add(self, vectors) -> None:
        for row in vectors.tolist():
            if isinstance(row[0], list):  # handle nested arrays
                for inner in row:
                    self.vectors.append(_normalize([float(x) for x in inner]))
            else:
                self.vectors.append(_normalize([float(x) for x in row]))

    def search(self, query, k: int):
        if query.ndim == 2:
            q = query.tolist()[0]
        else:
            q = query.tolist()
        q_norm = _normalize([float(x) for x in q])
        scores = []
        for idx, vector in enumerate(self.vectors):
            score = sum(x * y for x, y in zip(q_norm, vector))
            scores.append((score, idx))
        scores.sort(reverse=True)
        selected = scores[:k]
        distances = [[score for score, _ in selected]]
        indices = [[idx for _, idx in selected]]
        while len(distances[0]) < k:
            distances[0].append(0.0)
            indices[0].append(-1)
        return np.array(distances), np.array(indices)

    def reset(self) -> None:
        self.vectors = []

    def reconstruct_n(self, start: int, n: int):
        subset = self.vectors[start:start + n]
        return np.array(subset)


def normalize_L2(vectors) -> None:
    if vectors.ndim == 1:
        normalized = _normalize([float(x) for x in vectors.tolist()])
        return np.array(normalized)
    else:
        rows = []
        for row in vectors.tolist():
            rows.append(_normalize([float(x) for x in row]))
        return np.array(rows)


def write_index(index: IndexFlatIP, path: str) -> None:
    payload = {"dimension": index.dimension, "vectors": index.vectors}
    Path(path).write_text(json.dumps(payload))


def read_index(path: str) -> IndexFlatIP:
    payload = json.loads(Path(path).read_text())
    index = IndexFlatIP(payload["dimension"])
    index.vectors = payload["vectors"]
    return index


__all__ = ["IndexFlatIP", "normalize_L2", "write_index", "read_index", "IS_FAKE"]
