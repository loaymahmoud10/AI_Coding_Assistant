"""Explain programming code using the shared LLM service."""

from __future__ import annotations

from src.prompts.code_explainer import CODE_EXPLAINER_PROMPT
from src.services.llm_service import LLMService


class CodeExplainerService:
    """Generate explanations for programming questions and code."""

    def __init__(self, llm_service: LLMService | None = None) -> None:
        """Initialize the code explainer with the shared LLM boundary."""

        self._llm_service = llm_service or LLMService()

    def explain(
        self,
        user_message: str,
        context: str | None = None,
    ) -> str:
        """Explain the user's programming request."""

        if not user_message.strip():
            raise ValueError("A non-empty user message is required.")

        context_text = context.strip() if context else "No additional context."

        messages = CODE_EXPLAINER_PROMPT.format_messages(
            user_message=user_message,
            context=context_text,
        )

        response = self._llm_service.invoke(messages)

        return response.content