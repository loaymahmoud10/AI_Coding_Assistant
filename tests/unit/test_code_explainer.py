"""Unit tests for the code explanation service."""

from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage

from src.services.code_explainer import CodeExplainerService


def test_explain_calls_llm_and_returns_response() -> None:
    """Return the LLM explanation for a valid programming request."""

    llm_service = Mock()
    llm_service.invoke.return_value = AIMessage(
        content="A decorator modifies the behavior of a function."
    )

    service = CodeExplainerService(llm_service=llm_service)

    result = service.explain(
        "Explain this Python decorator.",
    )

    assert result == "A decorator modifies the behavior of a function."
    llm_service.invoke.assert_called_once()


def test_explain_passes_context_to_prompt() -> None:
    """Include supplied programming context in the LLM request."""

    llm_service = Mock()
    llm_service.invoke.return_value = AIMessage(
        content="This function calculates the sum."
    )

    service = CodeExplainerService(llm_service=llm_service)

    result = service.explain(
        "Explain this function.",
        context="def add(a, b): return a + b",
    )

    assert result == "This function calculates the sum."
    llm_service.invoke.assert_called_once()


def test_explain_rejects_empty_message() -> None:
    """Reject an empty programming request before calling the LLM."""

    llm_service = Mock()

    service = CodeExplainerService(llm_service=llm_service)

    with pytest.raises(
        ValueError,
        match="non-empty user message",
    ):
        service.explain("   ")

    llm_service.invoke.assert_not_called()