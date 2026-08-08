"""Unit tests for intent classification."""

from unittest.mock import Mock

import pytest

from src.models.schemas import Intent, IntentResult
from src.services.intent_classifier import IntentClassifierService


def test_classify_returns_explain_intent() -> None:
    """Return EXPLAIN when the LLM classifies a request as explanation."""

    llm_service = Mock()
    llm_service.invoke_structured.return_value = IntentResult(
        intent=Intent.EXPLAIN
    )

    service = IntentClassifierService(llm_service=llm_service)

    result = service.classify("Explain what this Python function does.")

    assert result == Intent.EXPLAIN
    llm_service.invoke_structured.assert_called_once()


def test_classify_returns_generate_intent() -> None:
    """Return GENERATE when the LLM classifies a request as generation."""

    llm_service = Mock()
    llm_service.invoke_structured.return_value = IntentResult(
        intent=Intent.GENERATE
    )

    service = IntentClassifierService(llm_service=llm_service)

    result = service.classify("Write a Python REST API.")

    assert result == Intent.GENERATE
    llm_service.invoke_structured.assert_called_once()


def test_classify_rejects_empty_message() -> None:
    """Reject an empty user request before calling the LLM."""

    llm_service = Mock()
    service = IntentClassifierService(llm_service=llm_service)

    with pytest.raises(
        ValueError,
        match="non-empty user message",
    ):
        service.classify("   ")

    llm_service.invoke_structured.assert_not_called()