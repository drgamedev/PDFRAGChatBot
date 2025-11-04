from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List

from backend.models.schemas import Citation


@dataclass
class GuardrailConfig:
    require_citations: bool = True
    blocked_phrases: List[str] = (
        "capital of",
        "latest sports",
        "stock price",
    )


class Guardrails:
    def __init__(self, config: GuardrailConfig | None = None) -> None:
        self.config = config or GuardrailConfig()

    def is_query_allowed(self, query: str) -> bool:
        lowered = query.lower()
        return not any(phrase in lowered for phrase in self.config.blocked_phrases)

    def enforce_answer(self, answer: str, citations: Iterable[Citation]) -> str:
        if not self.config.require_citations:
            return answer
        if "I don’t have that in the provided documents." in answer:
            return answer
        if not list(citations):
            return "I don’t have that in the provided documents."
        return answer

    def redact_pii(self, text: str) -> str:
        email_pattern = re.compile(r"[\w\.-]+@[\w\.-]+")
        phone_pattern = re.compile(r"\b\d{3}[\- ]?\d{3}[\- ]?\d{4}\b")
        ssn_pattern = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
        redacted = ssn_pattern.sub("[SSN REDACTED]", text)
        redacted = phone_pattern.sub("[PHONE REDACTED]", redacted)
        redacted = email_pattern.sub("[EMAIL REDACTED]", redacted)
        return redacted


__all__ = ["Guardrails", "GuardrailConfig"]
