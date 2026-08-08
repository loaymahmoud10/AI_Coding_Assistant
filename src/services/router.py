"""Route classified coding-assistant requests to the correct service."""

from __future__ import annotations

from src.models.schemas import Intent
from src.services.code_explainer import CodeExplainerService


class AssistantRouter:
    """Route supported intents to their corresponding application service."""

    def __init__(
        self,
        code_explainer: CodeExplainerService | None = None,
    ) -> None:
        """Initialize the router with the available explanation service."""

        self._code_explainer = code_explainer or CodeExplainerService()

    def route(
        self,
        *,
        intent: Intent,
        user_message: str,
        context: str | None = None,
    ) -> str:
        """Route a classified request to the appropriate service."""

        if intent == Intent.EXPLAIN:
            return self._code_explainer.explain(
                user_message=user_message,
                context=context,
            )

        if intent == Intent.GENERATE:
            raise NotImplementedError(
                "Code generation is not available yet."
            )

        raise ValueError(f"Unsupported intent: {intent!r}")