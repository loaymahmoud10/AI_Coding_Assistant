"""Unit tests for application orchestration."""

from unittest.mock import Mock

from src.models.schemas import (
    ChatMessage,
    Intent,
    MemoryRetrievalResult,
)
from src.services.assistant_service import AssistantService


def test_process_message_orchestrates_explanation_flow() -> None:
    """Process a user message through memory, classification, and routing."""

    memory_service = Mock()
    memory_service.retrieve_context.return_value = MemoryRetrievalResult(
        query="Explain decorators.",
        messages=[],
    )

    intent_classifier = Mock()
    intent_classifier.classify.return_value = Intent.EXPLAIN

    router = Mock()
    router.route.return_value = "Decorators modify function behavior."

    service = AssistantService(
        memory_service=memory_service,
        intent_classifier=intent_classifier,
        router=router,
    )

    user_message = ChatMessage(
        role="user",
        content="Explain decorators.",
        session_id="session-123",
        created_at="2026-08-08T05:00:00Z",
    )

    result = service.process_message(user_message)

    assert result.role == "assistant"
    assert result.content == "Decorators modify function behavior."
    assert result.session_id == "session-123"

    memory_service.save_turn.assert_called()
    intent_classifier.classify.assert_called_once_with(
        "Explain decorators."
    )
    memory_service.retrieve_context.assert_called_once_with(
        query="Explain decorators.",
        session_id="session-123",
    )
    router.route.assert_called_once()


def test_process_message_passes_memory_to_router() -> None:
    """Retrieved conversation memory becomes router context."""

    memory_service = Mock()

    memory_message = ChatMessage(
        role="assistant",
        content="We previously discussed Python decorators.",
        session_id="session-123",
        created_at="2026-08-08T05:01:00Z",
    )

    memory_service.retrieve_context.return_value = MemoryRetrievalResult(
        query="Tell me more.",
        messages=[memory_message],
    )

    intent_classifier = Mock()
    intent_classifier.classify.return_value = Intent.EXPLAIN

    router = Mock()
    router.route.return_value = "Here is more information."

    service = AssistantService(
        memory_service=memory_service,
        intent_classifier=intent_classifier,
        router=router,
    )

    user_message = ChatMessage(
        role="user",
        content="Tell me more.",
        session_id="session-123",
        created_at="2026-08-08T05:02:00Z",
    )

    service.process_message(user_message)

    router.route.assert_called_once_with(
        intent=Intent.EXPLAIN,
        user_message="Tell me more.",
        context=(
            "assistant: We previously discussed Python decorators."
        ),
    )


def test_process_message_saves_assistant_response() -> None:
    """The generated assistant response is persisted as memory."""

    memory_service = Mock()
    memory_service.retrieve_context.return_value = MemoryRetrievalResult(
        query="Explain loops.",
        messages=[],
    )

    intent_classifier = Mock()
    intent_classifier.classify.return_value = Intent.EXPLAIN

    router = Mock()
    router.route.return_value = "A loop repeats a block of code."

    service = AssistantService(
        memory_service=memory_service,
        intent_classifier=intent_classifier,
        router=router,
    )

    user_message = ChatMessage(
        role="user",
        content="Explain loops.",
        session_id="session-456",
        created_at="2026-08-08T05:03:00Z",
    )

    result = service.process_message(user_message)

    assert result.role == "assistant"
    assert result.content == "A loop repeats a block of code."

    assert memory_service.save_turn.call_count == 2

    saved_assistant_message = (
        memory_service.save_turn.call_args_list[1].args[0]
    )

    assert saved_assistant_message.role == "assistant"
    assert saved_assistant_message.session_id == "session-456"
    assert saved_assistant_message.content == (
        "A loop repeats a block of code."
    )