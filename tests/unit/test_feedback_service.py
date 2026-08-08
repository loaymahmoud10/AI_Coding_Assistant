"""Unit tests for the feedback learning service."""

from unittest.mock import Mock

import pytest

from src.services.feedback_service import FeedbackService


def test_learn_solution_stores_user_feedback() -> None:
    """A supplied solution should be passed to the ingestion service."""

    rag_ingest_service = Mock()
    rag_ingest_service.ingest_text.return_value = 2

    service = FeedbackService(
        rag_ingest_service=rag_ingest_service,
    )

    result = service.learn_solution(
        "def reverse_string(value):\n    return value[::-1]",
        language="python",
    )

    assert result == 2

    rag_ingest_service.ingest_text.assert_called_once_with(
        "def reverse_string(value):\n    return value[::-1]",
        source="user_feedback",
        origin="user_feedback",
        content_type="programming_solution",
        language="python",
        framework="unknown",
        session_id="global",
    )


def test_learn_solution_accepts_framework() -> None:
    """Framework metadata should be passed to the ingestion service."""

    rag_ingest_service = Mock()

    service = FeedbackService(
        rag_ingest_service=rag_ingest_service,
    )

    service.learn_solution(
        "FastAPI endpoint implementation",
        language="python",
        framework="fastapi",
    )

    rag_ingest_service.ingest_text.assert_called_once_with(
        "FastAPI endpoint implementation",
        source="user_feedback",
        origin="user_feedback",
        content_type="programming_solution",
        language="python",
        framework="fastapi",
        session_id="global",
    )


def test_learn_solution_rejects_empty_solution() -> None:
    """Empty feedback should be rejected before ingestion."""

    rag_ingest_service = Mock()

    service = FeedbackService(
        rag_ingest_service=rag_ingest_service,
    )

    with pytest.raises(
        ValueError,
        match="A non-empty solution is required.",
    ):
        service.learn_solution("   ")

    rag_ingest_service.ingest_text.assert_not_called()


def test_is_solution_detects_python_function() -> None:
    """Python function definitions should be recognized as solutions."""

    service = FeedbackService(
        rag_ingest_service=Mock(),
    )

    solution = """def reverse_string(value):
    return value[::-1]"""

    assert service.is_solution(solution) is True


def test_is_solution_detects_markdown_code_block() -> None:
    """Markdown code blocks should be recognized as solutions."""

    service = FeedbackService(
        rag_ingest_service=Mock(),
    )

    solution = (
        "Here is the solution:\n\n"
        "```rust\n"
        "fn main() {\n"
        '    println!("Hello");\n'
        "}\n"
        "```"
    )

    assert service.is_solution(solution) is True


def test_is_solution_rejects_new_programming_request() -> None:
    """A programming question should not be treated as supplied code."""

    service = FeedbackService(
        rag_ingest_service=Mock(),
    )

    request = (
        'Write Python code that raises a ValueError '
        'with the message "test error".'
    )

    assert service.is_solution(request) is False


def test_is_solution_rejects_normal_text() -> None:
    """Normal conversational text should not be treated as code."""

    service = FeedbackService(
        rag_ingest_service=Mock(),
    )

    assert service.is_solution("Can you explain this algorithm?") is False