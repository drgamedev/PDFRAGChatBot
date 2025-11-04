from __future__ import annotations

from typing import Iterable, List, Sequence

float32 = "float32"


class SimpleArray:
    def __init__(self, data: Iterable[float] | Iterable[Iterable[float]] | "SimpleArray") -> None:
        if isinstance(data, SimpleArray):
            data = data.tolist()
        iterator = iter(data)
        try:
            first = next(iterator)
        except StopIteration:
            self._data = []
            self._ndim = 1
            return
        if isinstance(first, (list, tuple, SimpleArray)):
            rows: List[List[float]] = []
            first_row = first.tolist() if isinstance(first, SimpleArray) else [float(x) for x in first]
            rows.append(first_row)
            for row in iterator:
                if isinstance(row, SimpleArray):
                    rows.append([float(x) for x in row.tolist()])
                else:
                    rows.append([float(x) for x in row])
            self._data = rows
            self._ndim = 2
        else:
            values = [float(first)]
            for item in iterator:
                values.append(float(item))
            self._data = values
            self._ndim = 1

    def astype(self, dtype: object) -> "SimpleArray":  # noqa: ARG002 - dtype ignored
        return SimpleArray(self._data)

    def tolist(self) -> List[float] | List[List[float]]:
        if self._ndim == 2:
            return [list(row) for row in self._data]  # type: ignore[return-value]
        return list(self._data)  # type: ignore[return-value]

    @property
    def ndim(self) -> int:
        return self._ndim

    @property
    def shape(self) -> tuple[int, ...]:
        if self._ndim == 2:
            rows = self._data  # type: ignore[assignment]
            return (len(rows), len(rows[0]) if rows else 0)
        return (len(self._data),)

    def __len__(self) -> int:
        return len(self.tolist())

    def __iter__(self):
        return iter(self.tolist())

    def __getitem__(self, index):
        data = self.tolist()
        if isinstance(index, slice):
            return SimpleArray(data[index])
        if isinstance(index, list):
            return SimpleArray([data[i] for i in index])
        value = data[index]
        if isinstance(value, list):
            return SimpleArray(value)
        return value


def array(data: Iterable[float] | Iterable[Iterable[float]], dtype: object | None = None) -> SimpleArray:  # noqa: ARG001 - dtype
    return SimpleArray(data)


def stack(arrays: Sequence[SimpleArray | Iterable[float]]) -> SimpleArray:
    stacked = []
    for arr in arrays:
        if isinstance(arr, SimpleArray):
            stacked.append(list(arr.tolist()))
        else:
            stacked.append([float(x) for x in arr])
    return SimpleArray(stacked)


def expand_dims(arr: SimpleArray, axis: int = 0) -> SimpleArray:
    if arr.ndim == 1 and axis == 0:
        return SimpleArray([arr.tolist()])
    raise NotImplementedError("expand_dims currently supports adding a leading axis only")


def zeros(shape: Sequence[int], dtype: object | None = None) -> SimpleArray:  # noqa: ARG001 - dtype
    if len(shape) == 2:
        rows, cols = shape
        return SimpleArray([[0.0 for _ in range(cols)] for _ in range(rows)])
    if len(shape) == 1:
        (size,) = shape
        return SimpleArray([0.0 for _ in range(size)])
    raise NotImplementedError("Only 1D or 2D zeros supported")


def sqrt(value: float) -> float:
    return value ** 0.5


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


__all__ = [
    "SimpleArray",
    "array",
    "stack",
    "expand_dims",
    "zeros",
    "float32",
    "sqrt",
    "dot",
]
