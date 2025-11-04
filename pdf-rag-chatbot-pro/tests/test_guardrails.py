from backend.services.guardrails import Guardrails


def test_guardrails_blocks_out_of_scope() -> None:
    guardrails = Guardrails()
    assert guardrails.is_query_allowed("What is the capital of France?") is False


def test_guardrails_requires_citations() -> None:
    guardrails = Guardrails()
    answer = "Here is an answer"
    result = guardrails.enforce_answer(answer, [])
    assert result == "I don’t have that in the provided documents."


def test_guardrails_redacts_pii() -> None:
    guardrails = Guardrails()
    text = "Contact me at jane.doe@example.com or 555-123-4567"
    redacted = guardrails.redact_pii(text)
    assert "[EMAIL REDACTED]" in redacted
    assert "[PHONE REDACTED]" in redacted
