"""Unit tests for the assistant router."""

from unittest.mock import Mock

import pytest

from src.models.schemas import Intent
from src.services.router import AssistantRouter


def test_explain_routes_to_code_explainer() -> None:
    """EXPLAIN requests must be sent to the code explainer."""

    code_explainer = Mock()
    code_explainer.explain.return_value = "This code creates a list."

    router = AssistantRouter(code_explainer=code_explainer)

    result = router.route(
        intent=Intent.EXPLAIN,
        user_message="Explain this code.",
        context="numbers = [1, 2, 3]",
    )

    assert result == "This code creates a list."

    code_explainer.explain.assert_called_once_with(
        user_message="Explain this code.",
        context="numbers = [1, 2, 3]",
    )


def test_generate_routes_to_code_generator() -> None:
    """GENERATE requests must be sent to the code generator."""

    code_explainer = Mock()
    code_generator = Mock()
    code_generator.generate.return_value = "generated code"

    router = AssistantRouter(
        code_explainer=code_explainer,
        code_generator=code_generator,
    )

    result = router.route(
        intent=Intent.GENERATE,
        user_message="Write a Python API.",
        context="No relevant memory.",
    )

    assert result == "generated code"

    code_generator.generate.assert_called_once_with(
        user_message="Write a Python API.",
        context="No relevant memory.",
    )

    code_explainer.explain.assert_not_called()


def test_router_propagates_explainer_response() -> None:
    """Return the exact response produced by the explanation service."""

    code_explainer = Mock()
    code_explainer.explain.return_value = (
        "The function iterates over the input list."
    )

    router = AssistantRouter(code_explainer=code_explainer)

    result = router.route(
        intent=Intent.EXPLAIN,
        user_message="Explain this function.",
    )

    assert result == "The function iterates over the input list."


def test_router_propagates_generator_response() -> None:
    """Return the exact response produced by the generation service."""

    code_generator = Mock()
    code_generator.generate.return_value = (
        "def reverse_string(value):\n"
        "    return value[::-1]"
    )

    router = AssistantRouter(code_generator=code_generator)

    result = router.route(
        intent=Intent.GENERATE,
        user_message="Write a function to reverse a string.",
    )

    assert result == (
        "def reverse_string(value):\n"
        "    return value[::-1]"
    )

    code_generator.generate.assert_called_once_with(
        user_message="Write a function to reverse a string.",
        context=None,
    )


def test_router_rejects_unsupported_intent() -> None:
    """Unsupported intents should raise a validation error."""

    code_explainer = Mock()
    code_generator = Mock()

    router = AssistantRouter(
        code_explainer=code_explainer,
        code_generator=code_generator,
    )

    with pytest.raises(ValueError, match="Unsupported intent"):
        router.route(
            intent="unsupported",  # type: ignore[arg-type]
            user_message="Do something.",
        )