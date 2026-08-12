"""Repair generated Python code after execution failures."""

from __future__ import annotations

from src.prompts.code_repair import CODE_REPAIR_PROMPT
from src.services.llm_service import LLMService


class CodeRepairService:
    """Repair generated code using execution feedback."""

    def __init__(self, llm_service: LLMService | None = None) -> None:
        """Initialize the repair service."""

        self._llm_service = llm_service or LLMService()

    def repair(
        self,
        user_message: str,
        code: str,
        error: str,
        context: str | None = None,
    ) -> str:
        """Generate a corrected version of failed Python code."""

        if not user_message.strip():
            raise ValueError("A non-empty user message is required.")

        if not code.strip():
            raise ValueError("Code cannot be empty.")

        if not error.strip():
            raise ValueError("Execution error cannot be empty.")

        context_text = (
            context.strip()
            if context and context.strip()
            else "No additional context."
        )

        messages = CODE_REPAIR_PROMPT.format_messages(
            user_message=user_message,
            code=code,
            error=error,
            context=context_text,
        )

        response = self._llm_service.invoke(messages)

        return response.content