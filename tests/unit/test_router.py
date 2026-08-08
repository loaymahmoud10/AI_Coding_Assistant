"""Unit tests for the assistant router."""

from unittest.mock import Mock

import pytest

from src.models.schemas import AssistantResponse, GenerationResult, Intent
from src.services.router import AssistantRouter
from src.models.schemas import (
    ExecutionResult,
    GenerationResult,
    Intent,
)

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

    assert result == AssistantResponse(
        content="This code creates a list.",
        awaiting_feedback=False,
    )

    code_explainer.explain.assert_called_once_with(
        user_message="Explain this code.",
        context="numbers = [1, 2, 3]",
    )


def test_generate_routes_to_generation_pipeline() -> None:
    """GENERATE requests must be sent to the generation pipeline."""

    code_explainer = Mock()
    generation_pipeline = Mock()
    generation_pipeline.generate.return_value = GenerationResult(
        response="generated code",
        awaiting_feedback=False,
    )

    router = AssistantRouter(
        code_explainer=code_explainer,
        generation_pipeline=generation_pipeline,
    )

    result = router.route(
        intent=Intent.GENERATE,
        user_message="Write a Python API.",
        context="No relevant memory.",
    )

    assert result == AssistantResponse(
        content="generated code",
        awaiting_feedback=False,
    )

    generation_pipeline.generate.assert_called_once_with(
        user_message="Write a Python API.",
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

    assert result.content == (
        "The function iterates over the input list."
    )
    assert result.awaiting_feedback is False


def test_router_propagates_generator_response() -> None:
    """Return the exact response produced by the generation pipeline."""

    generation_pipeline = Mock()
    generation_pipeline.generate.return_value = GenerationResult(
        response=(
            "def reverse_string(value):\n"
            "    return value[::-1]"
        ),
        awaiting_feedback=False,
    )

    router = AssistantRouter(
        generation_pipeline=generation_pipeline,
    )

    result = router.route(
        intent=Intent.GENERATE,
        user_message="Write a function to reverse a string.",
    )

    assert result.content == (
        "def reverse_string(value):\n"
        "    return value[::-1]"
    )
    assert result.awaiting_feedback is False

    generation_pipeline.generate.assert_called_once_with(
        user_message="Write a function to reverse a string.",
    )


def test_generate_propagates_feedback_state() -> None:
    """The router should propagate the pipeline feedback state."""

    generation_pipeline = Mock()
    generation_pipeline.generate.return_value = GenerationResult(
        response="Please provide the correct solution.",
        awaiting_feedback=True,
    )

    router = AssistantRouter(
        generation_pipeline=generation_pipeline,
    )

    result = router.route(
        intent=Intent.GENERATE,
        user_message="Write a Rust red-black tree.",
    )

    assert result.content == "Please provide the correct solution."
    assert result.awaiting_feedback is True

    generation_pipeline.generate.assert_called_once_with(
        user_message="Write a Rust red-black tree.",
    )


def test_router_rejects_unsupported_intent() -> None:
    """Unsupported intents should raise a validation error."""

    code_explainer = Mock()
    generation_pipeline = Mock()

    router = AssistantRouter(
        code_explainer=code_explainer,
        generation_pipeline=generation_pipeline,
    )

    with pytest.raises(ValueError, match="Unsupported intent"):
        router.route(
            intent="unsupported",  # type: ignore[arg-type]
            user_message="Do something.",
        )

def test_router_passes_execution_result() -> None:
    """Generation execution results must be preserved by the router."""

    generation_pipeline = Mock()

    execution = ExecutionResult(
        stdout="Hello\n",
        stderr="",
        exit_code=0,
        execution_time_seconds=0.02,
    )

    generation_pipeline.generate.return_value = GenerationResult(
        response="print('Hello')",
        execution=execution,
        awaiting_feedback=False,
    )

    router = AssistantRouter(
        generation_pipeline=generation_pipeline,
    )

    result = router.route(
        intent=Intent.GENERATE,
        user_message="Write code that prints Hello.",
    )

    assert result.content == "print('Hello')"
    assert result.execution == execution
    assert result.awaiting_feedback is False

    generation_pipeline.generate.assert_called_once_with(
        user_message="Write code that prints Hello.",
    )