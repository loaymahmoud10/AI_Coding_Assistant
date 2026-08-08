"""Application-level orchestration for the AI Coding Assistant."""

from __future__ import annotations
from src.utils.helpers import utc_timestamp
from src.models.schemas import ChatMessage
from src.services.intent_classifier import IntentClassifierService
from src.services.memory_service import MemoryService
from src.services.router import AssistantRouter


class AssistantService:
    """Coordinate memory, intent classification, and request routing."""

    def __init__(
        self,
        memory_service: MemoryService | None = None,
        intent_classifier: IntentClassifierService | None = None,
        router: AssistantRouter | None = None,
    ) -> None:
        """Initialize the application services."""

        self._memory_service = memory_service or MemoryService()
        self._intent_classifier = (
            intent_classifier or IntentClassifierService()
        )
        self._router = router or AssistantRouter()

    def process_message(
        self,
        message: ChatMessage,
    ) -> ChatMessage:
        """Process one user message and return the assistant response."""

        self._memory_service.save_turn(message)

        intent = self._intent_classifier.classify(message.content)

        memory_result = self._memory_service.retrieve_context(
            query=message.content,
            session_id=message.session_id,
        )

        context = self._build_memory_context(memory_result.messages)

        response = self._router.route(
            intent=intent,
            user_message=message.content,
            context=context,
        )

        assistant_message = ChatMessage(
            role="assistant",
            content=response,
            session_id=message.session_id,
            created_at=utc_timestamp(),
        )

        self._memory_service.save_turn(assistant_message)

        return assistant_message

    @staticmethod
    def _build_memory_context(messages: list[ChatMessage]) -> str:
        """Convert retrieved conversation turns into prompt context."""

        if not messages:
            return "No relevant conversation memory was found."

        return "\n\n".join(
            f"{message.role}: {message.content}"
            for message in messages
        )