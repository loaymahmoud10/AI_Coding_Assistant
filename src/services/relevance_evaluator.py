"""Evaluate whether retrieved programming knowledge is relevant."""

from __future__ import annotations

from src.models.schemas import RelevanceDecision, RelevanceResult
from src.prompts.relevance_evaluator import RELEVANCE_EVALUATOR_PROMPT
from src.services.llm_service import LLMService


class RelevanceEvaluatorService:
    """Evaluate retrieved programming knowledge using the shared LLM."""

    def __init__(self, llm_service: LLMService | None = None) -> None:
        """Initialize the evaluator with the shared LLM boundary."""

        self._llm_service = llm_service or LLMService()

    def evaluate(
        self,
        user_message: str,
        retrieved_context: str,
    ) -> RelevanceDecision:
        """Evaluate whether retrieved context is relevant to the request."""

        if not user_message.strip():
            raise ValueError(
                "A non-empty user message is required."
            )

        if not retrieved_context.strip():
            raise ValueError(
                "Retrieved context is required."
            )

        messages = RELEVANCE_EVALUATOR_PROMPT.format_messages(
            user_message=user_message,
            retrieved_context=retrieved_context,
        )

        result = self._llm_service.invoke_structured(
            messages,
            RelevanceResult,
        )

        return result.decision