"""Unit tests for the assistant service."""

from unittest.mock import Mock

from src.models.schemas import (
    AssistantResponse,
    ChatMessage,
    ConversationState,
    ExecutionResult,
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
    router.route.return_value = AssistantResponse(
        content="Decorators modify function behavior.",
        awaiting_feedback=False,
    )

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

    intent_classifier.classify.assert_called_once_with(
        "Explain decorators."
    )

    router.route.assert_called_once_with(
        intent=Intent.EXPLAIN,
        user_message="Explain decorators.",
        context="No relevant conversation memory was found.",
    )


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
    router.route.return_value = AssistantResponse(
        content="Here is more information.",
        awaiting_feedback=False,
    )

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
    router.route.return_value = AssistantResponse(
        content="A loop repeats a block of code.",
        awaiting_feedback=False,
    )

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

    assert result.content == "A loop repeats a block of code."

    assert memory_service.save_turn.call_count == 2

    saved_assistant_message = memory_service.save_turn.call_args_list[
        1
    ].args[0]

    assert saved_assistant_message.role == "assistant"
    assert saved_assistant_message.content == (
        "A loop repeats a block of code."
    )
    assert saved_assistant_message.session_id == "session-456"
    
    
def test_process_message_enters_feedback_state() -> None:
    """A generation request requiring feedback should enter feedback state."""

    memory_service = Mock()
    memory_service.retrieve_context.return_value = MemoryRetrievalResult(
        query="Write a Rust red-black tree.",
        messages=[],
    )

    intent_classifier = Mock()
    intent_classifier.classify.return_value = Intent.GENERATE

    router = Mock()
    router.route.return_value = AssistantResponse(
        content=(
            "I couldn't find relevant knowledge for your request. "
            "Could you provide the correct solution or reference so I can "
            "learn it for future interactions?"
        ),
        awaiting_feedback=True,
    )

    feedback_service = Mock()
    conversation_state = Mock()
    conversation_state.get_state.return_value = ConversationState.NORMAL

    service = AssistantService(
        memory_service=memory_service,
        intent_classifier=intent_classifier,
        router=router,
        feedback_service=feedback_service,
        conversation_state=conversation_state,
    )

    user_message = ChatMessage(
        role="user",
        content="Write a Rust red-black tree.",
        session_id="session-789",
        created_at="2026-08-08T05:10:00Z",
    )

    result = service.process_message(user_message)

    assert result.content == (
        "I couldn't find relevant knowledge for your request. "
        "Could you provide the correct solution or reference so I can "
        "learn it for future interactions?"
    )

    conversation_state.set_state.assert_called_once_with(
        "session-789",
        ConversationState.AWAITING_FEEDBACK,
    )

    feedback_service.learn_solution.assert_not_called()
    
    
def test_process_message_learns_feedback_and_resets_state() -> None:
    """A response while awaiting feedback should learn the supplied solution."""

    memory_service = Mock()

    intent_classifier = Mock()

    router = Mock()

    feedback_service = Mock()

    conversation_state = Mock()
    conversation_state.get_state.return_value = (
        ConversationState.AWAITING_FEEDBACK
    )

    service = AssistantService(
        memory_service=memory_service,
        intent_classifier=intent_classifier,
        router=router,
        feedback_service=feedback_service,
        conversation_state=conversation_state,
    )

    solution = """def reverse_string(value):
    return value[::-1]"""

    user_message = ChatMessage(
        role="user",
        content=solution,
        session_id="session-789",
        created_at="2026-08-08T05:11:00Z",
    )

    result = service.process_message(user_message)

    assert result.role == "assistant"
    assert result.content == (
        "Thank you. I learned this solution and will use it "
        "for future requests."
    )

    feedback_service.learn_solution.assert_called_once_with(
        solution,
    )

    conversation_state.reset_state.assert_called_once_with(
        "session-789",
    )

    router.route.assert_not_called()
    
def test_process_message_allows_new_request_while_awaiting_feedback() -> None:
    """A new programming request should not be mistaken for feedback."""

    memory_service = Mock()
    memory_service.retrieve_context.return_value = MemoryRetrievalResult(
        query="Write Python code that raises a ValueError.",
        messages=[],
    )

    intent_classifier = Mock()
    intent_classifier.classify.return_value = Intent.GENERATE

    router = Mock()
    router.route.return_value = AssistantResponse(
        content='raise ValueError("test error")',
        awaiting_feedback=False,
    )

    feedback_service = Mock()

    conversation_state = Mock()
    conversation_state.get_state.return_value = (
        ConversationState.AWAITING_FEEDBACK
    )

    service = AssistantService(
        memory_service=memory_service,
        intent_classifier=intent_classifier,
        router=router,
        feedback_service=feedback_service,
        conversation_state=conversation_state,
    )

    user_message = ChatMessage(
        role="user",
        content='Write Python code that raises a ValueError with the message "test error".',
        session_id="session-789",
        created_at="2026-08-08T05:12:00Z",
    )

    result = service.process_message(user_message)

    assert result.content == 'raise ValueError("test error")'

    feedback_service.learn_solution.assert_not_called()

    intent_classifier.classify.assert_called_once_with(
        'Write Python code that raises a ValueError with the message "test error".'
    )

    router.route.assert_called_once_with(
        intent=Intent.GENERATE,
        user_message=(
            'Write Python code that raises a ValueError with the message '
            '"test error".'
        ),
        context="No relevant conversation memory was found.",
    )

def test_process_message_includes_execution_output() -> None:
    """Execution stdout should be included in the assistant response."""

    memory_service = Mock()
    memory_service.retrieve_context.return_value = MemoryRetrievalResult(
        query="Write code that prints Hello.",
        messages=[],
    )

    intent_classifier = Mock()
    intent_classifier.classify.return_value = Intent.GENERATE

    router = Mock()
    router.route.return_value = AssistantResponse(
        content='print("Hello")',
        execution=ExecutionResult(
            stdout="Hello\n",
            stderr="",
            exit_code=0,
            execution_time_seconds=0.02,
        ),
        awaiting_feedback=False,
    )

    service = AssistantService(
        memory_service=memory_service,
        intent_classifier=intent_classifier,
        router=router,
    )

    user_message = ChatMessage(
        role="user",
        content="Write code that prints Hello.",
        session_id="session-execution",
        created_at="2026-08-08T05:10:00Z",
    )

    result = service.process_message(user_message)

    assert 'print("Hello")' in result.content
    assert "### Execution Result" in result.content
    assert "Hello" in result.content
    assert "Exit code" in result.content
    assert "0" in result.content
    assert "Execution time" in result.content


def test_process_message_includes_execution_error() -> None:
    """Execution stderr should be included when generated code fails."""

    memory_service = Mock()
    memory_service.retrieve_context.return_value = MemoryRetrievalResult(
        query="Write code with an error.",
        messages=[],
    )

    intent_classifier = Mock()
    intent_classifier.classify.return_value = Intent.GENERATE

    router = Mock()
    router.route.return_value = AssistantResponse(
        content='raise ValueError("bad input")',
        execution=ExecutionResult(
            stdout="",
            stderr='ValueError: bad input\n',
            exit_code=1,
            execution_time_seconds=0.03,
        ),
        awaiting_feedback=False,
    )

    service = AssistantService(
        memory_service=memory_service,
        intent_classifier=intent_classifier,
        router=router,
    )

    user_message = ChatMessage(
        role="user",
        content="Write code with an error.",
        session_id="session-error",
        created_at="2026-08-08T05:11:00Z",
    )

    result = service.process_message(user_message)

    assert 'raise ValueError("bad input")' in result.content
    assert "### Execution Result" in result.content
    assert "ValueError: bad input" in result.content
    assert "Exit code" in result.content
    assert "1" in result.content