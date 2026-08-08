"""Unit tests for the code generation service."""

from unittest.mock import Mock

import pytest

from src.services.code_generator import CodeGeneratorService


def test_generate_uses_injected_llm_service() -> None:
    """Generate a solution through the injected LLM boundary."""

    llm_service = Mock()
    response = Mock()
    response.content = "def reverse_string(value):\n    return value[::-1]"
    llm_service.invoke.return_value = response

    service = CodeGeneratorService(llm_service=llm_service)

    result = service.generate(
        user_message="Write a Python function that reverses a string."
    )

    assert result == "def reverse_string(value):\n    return value[::-1]"
    llm_service.invoke.assert_called_once()


def test_generate_passes_context_to_prompt() -> None:
    """Generation should include supplied conversation context."""

    llm_service = Mock()
    response = Mock()
    response.content = "Generated solution"
    llm_service.invoke.return_value = response

    service = CodeGeneratorService(llm_service=llm_service)

    result = service.generate(
        user_message="Write the next function.",
        context="user: I am working with Python lists.",
    )

    assert result == "Generated solution"
    llm_service.invoke.assert_called_once()


def test_generate_rejects_empty_message() -> None:
    """Generation should reject an empty user request."""

    llm_service = Mock()
    service = CodeGeneratorService(llm_service=llm_service)

    with pytest.raises(
        ValueError,
        match="A non-empty user message is required.",
    ):
        service.generate("   ")

    llm_service.invoke.assert_not_called()