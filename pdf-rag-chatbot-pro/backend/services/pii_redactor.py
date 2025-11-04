from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
LOGGER = logging.getLogger(__name__)

try:  # pragma: no cover - optional dependency
    import spacy
except Exception:  # pragma: no cover - optional
    spacy = None  # type: ignore


EMAIL_RE = re.compile(r"[\w\.-]+@[\w\.-]+")
PHONE_RE = re.compile(r"\b\d{3}[\- ]?\d{3}[\- ]?\d{4}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


@dataclass
class RedactorConfig:
    enabled: bool = os.getenv("PII_REDACTION", "false").lower() == "true"
    use_spacy: bool = False
    language_model: str = "en_core_web_sm"


class PIIRedactor:
    def __init__(self, config: RedactorConfig | None = None) -> None:
        self.config = config or RedactorConfig()
        self._nlp = None
        if self.config.enabled and self.config.use_spacy and spacy is not None:
            try:
                self._nlp = spacy.load(self.config.language_model)
            except Exception as exc:  # pragma: no cover
                LOGGER.warning("spaCy model unavailable (%s)", exc)

    def redact(self, text: str) -> str:
        if not self.config.enabled:
            return text
        redacted = SSN_RE.sub("[SSN REDACTED]", text)
        redacted = PHONE_RE.sub("[PHONE REDACTED]", redacted)
        redacted = EMAIL_RE.sub("[EMAIL REDACTED]", redacted)
        if self._nlp is None:
            return redacted
        doc = self._nlp(redacted)
        masked = redacted
        for ent in doc.ents:
            if ent.label_ in {"PERSON", "ORG", "GPE"}:
                masked = masked.replace(ent.text, "[REDACTED]")
        return masked


__all__ = ["PIIRedactor", "RedactorConfig"]
