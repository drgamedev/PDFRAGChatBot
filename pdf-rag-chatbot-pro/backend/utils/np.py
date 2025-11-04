try:  # pragma: no cover - optional dependency
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover - fallback
    from backend.utils import simple_numpy as np  # type: ignore

__all__ = ["np"]
