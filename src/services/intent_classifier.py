"""Classify user requests into supported assistant intents."""

from __future__ import annotations

from src.models.schemas import Intent, IntentResult
from src.prompts.intent_classifier import INTENT_CLASSIFIER_PROMPT
from src.services.llm_service import LLMService


class IntentClassifierService:
    """Classify coding-assistant requests using the shared LLM service."""

    def __init__(self, llm_service: LLMService | None = None) -> None:
        """Initialize the classifier with the shared LLM boundary."""

        self._llm_service = llm_service or LLMService()

    def classify(self, user_message: str) -> Intent:
        """Classify a non-empty user message."""

        if not user_message.strip():
            raise ValueError("A non-empty user message is required.")

        messages = INTENT_CLASSIFIER_PROMPT.format_messages(
            user_message=user_message,
        )

        result = self._llm_service.invoke_structured(
            messages=messages,
            schema=IntentResult,
        )

        return result.intent