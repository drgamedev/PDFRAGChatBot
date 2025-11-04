from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional


@dataclass
class FieldInfo:
    default: Any = None
    default_factory: Optional[Callable[[], Any]] = None


def Field(default: Any = None, default_factory: Optional[Callable[[], Any]] = None, **_: Any) -> FieldInfo:
    return FieldInfo(default=default, default_factory=default_factory)


class BaseModel:
    def __init__(self, **data: Any) -> None:
        annotations = getattr(self, "__annotations__", {})
        for name, annotation in annotations.items():
            value = data.pop(name, _missing)
            attr = getattr(self.__class__, name, _missing)
            if isinstance(attr, FieldInfo):
                if value is _missing:
                    if attr.default_factory is not None:
                        value = attr.default_factory()
                    elif attr.default is not None:
                        value = attr.default
                    else:
                        value = None
            elif attr is not _missing and value is _missing:
                value = attr
            elif value is _missing:
                value = None
            setattr(self, name, value)
        for key, val in data.items():
            setattr(self, key, val)

    def dict(self) -> Dict[str, Any]:
        annotations = getattr(self, "__annotations__", {})
        result: Dict[str, Any] = {}
        for name in annotations:
            value = getattr(self, name)
            if isinstance(value, BaseModel):
                result[name] = value.dict()
            elif isinstance(value, list):
                result[name] = [item.dict() if isinstance(item, BaseModel) else item for item in value]
            else:
                result[name] = value
        return result

    def __repr__(self) -> str:
        fields = ", ".join(f"{key}={value!r}" for key, value in self.dict().items())
        return f"{self.__class__.__name__}({fields})"


class HttpUrl(str):
    pass


def conint(**kwargs: Any) -> type:
    return int


_missing = object()

__all__ = ["BaseModel", "Field", "HttpUrl", "conint"]
