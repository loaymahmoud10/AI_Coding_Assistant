"""Unit tests for the relevance evaluator service."""

from unittest.mock import Mock

import pytest

from src.models.schemas import RelevanceDecision, RelevanceResult
from src.services.relevance_evaluator import RelevanceEvaluatorService


def test_evaluate_returns_relevant_decision() -> None:
    """Return RELEVANT when the LLM evaluates context as relevant."""

    llm_service = Mock()
    llm_service.invoke_structured.return_value = RelevanceResult(
        decision=RelevanceDecision.RELEVANT
    )

    service = RelevanceEvaluatorService(
        llm_service=llm_service,
    )

    result = service.evaluate(
        user_message="Create a FastAPI endpoint.",
        retrieved_context="FastAPI routing and endpoint examples.",
    )

    assert result == RelevanceDecision.RELEVANT

    llm_service.invoke_structured.assert_called_once()


def test_evaluate_returns_not_relevant_decision() -> None:
    """Return NOT_RELEVANT when the retrieved context is unsuitable."""

    llm_service = Mock()
    llm_service.invoke_structured.return_value = RelevanceResult(
        decision=RelevanceDecision.NOT_RELEVANT
    )

    service = RelevanceEvaluatorService(
        llm_service=llm_service,
    )

    result = service.evaluate(
        user_message="Write a React application.",
        retrieved_context="Python file-system utilities.",
    )

    assert result == RelevanceDecision.NOT_RELEVANT

    llm_service.invoke_structured.assert_called_once()


def test_evaluate_rejects_empty_user_message() -> None:
    """Reject an empty user request before calling the LLM."""

    llm_service = Mock()

    service = RelevanceEvaluatorService(
        llm_service=llm_service,
    )

    with pytest.raises(
        ValueError,
        match="A non-empty user message is required.",
    ):
        service.evaluate(
            user_message="   ",
            retrieved_context="Some programming knowledge.",
        )

    llm_service.invoke_structured.assert_not_called()


def test_evaluate_rejects_empty_context() -> None:
    """Reject missing retrieved context before calling the LLM."""

    llm_service = Mock()

    service = RelevanceEvaluatorService(
        llm_service=llm_service,
    )

    with pytest.raises(
        ValueError,
        match="Retrieved context is required.",
    ):
        service.evaluate(
            user_message="Create a Python API.",
            retrieved_context="   ",
        )

    llm_service.invoke_structured.assert_not_called()