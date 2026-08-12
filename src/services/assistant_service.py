"""Application-level orchestration for the AI Coding Assistant."""

from __future__ import annotations

from src.models.schemas import (
    AssistantResponse,
    ChatMessage,
    ConversationState,
    Intent,
)
from src.services.conversation_state import ConversationStateService
from src.services.feedback_service import FeedbackService
from src.services.intent_classifier import IntentClassifierService
from src.services.memory_service import MemoryService
from src.services.router import AssistantRouter
from src.utils.helpers import utc_timestamp


class AssistantService:
    """Coordinate memory, feedback, intent classification, and routing."""

    def __init__(
        self,
        memory_service: MemoryService | None = None,
        intent_classifier: IntentClassifierService | None = None,
        router: AssistantRouter | None = None,
        feedback_service: FeedbackService | None = None,
        conversation_state: ConversationStateService | None = None,
    ) -> None:
        """Initialize the application services."""

        self._memory_service = memory_service or MemoryService()
        self._intent_classifier = (
            intent_classifier or IntentClassifierService()
        )
        self._router = router or AssistantRouter()
        self._feedback_service = feedback_service or FeedbackService()
        self._conversation_state = (
            conversation_state or ConversationStateService()
        )

    def process_message(
        self,
        message: ChatMessage,
    ) -> ChatMessage:
        """Process one user message and return the assistant response."""

        self._memory_service.save_turn(message)

        state = self._conversation_state.get_state(
            message.session_id
        )

        intent = self._intent_classifier.classify(
            message.content
        )

        if state == ConversationState.AWAITING_FEEDBACK:
            if not isinstance(intent, Intent):
                return self._process_feedback(message)

            self._conversation_state.reset_state(
                message.session_id
            )

        memory_result = self._memory_service.retrieve_context(
            query=message.content,
            session_id=message.session_id,
        )

        context = self._build_memory_context(
            memory_result.messages
        )

        result = self._router.route(
            intent=intent,
            user_message=message.content,
            context=context,
        )

        if result.awaiting_feedback:
            self._conversation_state.set_state(
                message.session_id,
                ConversationState.AWAITING_FEEDBACK,
            )

        response_content = self._format_response(result)

        assistant_message = self._create_assistant_message(
            message,
            response_content,
            sources=result.sources,
        )

        self._memory_service.save_turn(assistant_message)

        return assistant_message

    def _process_feedback(
        self,
        message: ChatMessage,
    ) -> ChatMessage:
        """Learn the supplied solution and return to normal state."""

        self._feedback_service.learn_solution(
            message.content,
        )

        self._conversation_state.reset_state(
            message.session_id
        )

        assistant_message = self._create_assistant_message(
            message,
            (
                "Thank you. I learned this solution and will use it "
                "for future requests."
            ),
        )

        self._memory_service.save_turn(assistant_message)

        return assistant_message

    @staticmethod
    def _format_response(
        result: AssistantResponse,
    ) -> str:
        """Format the assistant response and optional execution result."""

        if result.execution is None:
            return result.content

        execution = result.execution

        parts = [
            result.content,
            "",
            "### Execution Result",
        ]

        if execution.stdout:
            parts.extend(
                [
                    "",
                    "**Output:**",
                    "```text",
                    execution.stdout.rstrip(),
                    "```",
                ]
            )

        if execution.stderr:
            parts.extend(
                [
                    "",
                    "**Error:**",
                    "```text",
                    execution.stderr.rstrip(),
                    "```",
                ]
            )

        parts.extend(
            [
                "",
                f"**Exit code:** `{execution.exit_code}`",
                (
                    "**Execution time:** "
                    f"`{execution.execution_time_seconds:.4f}s`"
                ),
            ]
        )

        return "\n".join(parts)

    @staticmethod
    def _create_assistant_message(
        user_message: ChatMessage,
        response: str,
        sources: list | None = None,
    ) -> ChatMessage:
        """Create an assistant conversation message."""

        return ChatMessage(
            role="assistant",
            content=response,
            session_id=user_message.session_id,
            created_at=utc_timestamp(),
            sources=sources or [],
        )

    @staticmethod
    def _build_memory_context(
        messages: list[ChatMessage],
    ) -> str:
        """Convert retrieved conversation turns into prompt context."""

        if not messages:
            return "No relevant conversation memory was found."

        return "\n\n".join(
            f"{message.role}: {message.content}"
            for message in messages
        )