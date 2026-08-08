"""Generate Python programming solutions using the shared LLM service."""

from __future__ import annotations

from src.prompts.code_generator import CODE_GENERATOR_PROMPT
from src.services.llm_service import LLMService


class CodeGeneratorService:
    """Generate Python programming solutions using the shared LLM boundary."""

    def __init__(
        self,
        llm_service: LLMService | None = None,
    ) -> None:
        """Initialize the code generator with the shared LLM boundary."""

        self._llm_service = llm_service or LLMService()

    def generate(
        self,
        user_message: str,
        context: str | None = None,
    ) -> str:
        """Generate a Python solution for the user's request."""

        if not user_message.strip():
            raise ValueError(
                "A non-empty user message is required."
            )

        context_text = (
            context.strip()
            if context
            else "No additional context."
        )

        python_instruction = (
            "IMPORTANT: This is a Python coding assistant. "
            "Generate Python code only. "
            "Do not generate Rust, JavaScript, C++, Java, "
            "or code in any other programming language."
        )

        generation_request = (
            f"{python_instruction}\n\n"
            f"User request:\n{user_message}"
        )

        messages = CODE_GENERATOR_PROMPT.format_messages(
            user_message=generation_request,
            context=context_text,
        )

        response = self._llm_service.invoke(messages)

        return response.content