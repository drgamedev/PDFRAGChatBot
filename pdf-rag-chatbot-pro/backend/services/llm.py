from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Iterable, List

from backend.models.schemas import Citation

LOGGER = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a precise assistant that must answer only from the provided context chunks. If the "
    "information is missing or uncertain, say “I don’t have that in the provided documents.” Always "
    "include short quotes and page-numbered citations in the format [DocName p.X]. Keep answers under "
    "150 words unless the user selects “Verbose”."
)


@dataclass
class LLMConfig:
    provider: str = os.getenv("LLM_PROVIDER", "openai")
    model: str = os.getenv("LLM_MODEL", "gpt-4-turbo-preview")
    temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))


class LLMProvider:
    def generate(
        self,
        question: str,
        context: str,
        mode: str = "concise",
        citations: Iterable[Citation] | None = None,
        temperature: float | None = None,
    ) -> str:  # pragma: no cover - interface
        raise NotImplementedError


class OpenAILLMProvider(LLMProvider):
    def __init__(self, config: LLMConfig) -> None:
        from openai import OpenAI

        self._client = OpenAI()
        self._model = config.model
        self._temperature = config.temperature

    def generate(
        self,
        question: str,
        context: str,
        mode: str = "concise",
        citations: Iterable[Citation] | None = None,
        temperature: float | None = None,
    ) -> str:
        response = self._client.responses.create(
            model=self._model,
            temperature=temperature or self._temperature,
            input=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Question: {question}\nContext (doc/page refs):\n{context}\nMode: {mode}",
                },
            ],
        )
        return response.output[0].content[0].text  # type: ignore[index]


class LocalTemplateLLM(LLMProvider):
    def __init__(self, config: LLMConfig | None = None) -> None:
        self._config = config or LLMConfig()

    def generate(
        self,
        question: str,
        context: str,
        mode: str = "concise",
        citations: Iterable[Citation] | None = None,
        temperature: float | None = None,
    ) -> str:
        del temperature  # unused in deterministic fallback
        lines: List[str] = []
        lines.append(f"Answer mode: {mode}. Question: {question}")
        if not context.strip():
            return "I don’t have that in the provided documents."
        lines.append("Key points from context:")
        snippets = [line.strip() for line in context.splitlines() if line.strip()]
        for snippet in snippets[:3]:
            lines.append(f"- {snippet}")
        if citations:
            rendered = ", ".join(f"[{citation.doc_name} p.{citation.page}]" for citation in citations)
            lines.append(f"Citations: {rendered}")
        return "\n".join(lines)


class HFLocalLLM(LLMProvider):
    def __init__(self, config: LLMConfig) -> None:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - heavy dependency optional
            raise RuntimeError("Transformers not installed") from exc

        model_name = config.model or "meta-llama/Llama-3-8b-Instruct"
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForCausalLM.from_pretrained(model_name)
        self._temperature = config.temperature

    def generate(
        self,
        question: str,
        context: str,
        mode: str = "concise",
        citations: Iterable[Citation] | None = None,
        temperature: float | None = None,
    ) -> str:
        prompt = f"{SYSTEM_PROMPT}\nQuestion: {question}\nContext: {context}\nMode: {mode}"
        encoded = self._tokenizer(prompt, return_tensors="pt")
        output = self._model.generate(**encoded, max_new_tokens=256, temperature=temperature or self._temperature)
        return self._tokenizer.decode(output[0], skip_special_tokens=True)


def build_llm_provider(config: LLMConfig | None = None) -> LLMProvider:
    config = config or LLMConfig()
    provider = config.provider.lower()

    if provider == "openai" and os.getenv("OPENAI_API_KEY"):
        LOGGER.info("Using OpenAI LLM: %s", config.model)
        return OpenAILLMProvider(config)

    if provider in {"hf", "hf_local", "huggingface"}:
        try:
            return HFLocalLLM(config)
        except Exception as exc:  # pragma: no cover
            LOGGER.warning("Failed to initialize HF LLM (%s); falling back to template", exc)

    LOGGER.warning("Falling back to templated local LLM; provide OPENAI_API_KEY for production.")
    return LocalTemplateLLM(config)


__all__ = [
    "LLMConfig",
    "LLMProvider",
    "OpenAILLMProvider",
    "HFLocalLLM",
    "LocalTemplateLLM",
    "build_llm_provider",
    "SYSTEM_PROMPT",
]
