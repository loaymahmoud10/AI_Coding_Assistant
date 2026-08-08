"""Route classified coding-assistant requests to the correct service."""

from __future__ import annotations

from src.models.schemas import (
    AssistantResponse,
    GenerationResult,
    Intent,
)
from src.services.code_explainer import CodeExplainerService
from src.services.generation_pipeline import GenerationPipelineService


class AssistantRouter:
    """Route supported intents to their corresponding application service."""

    def __init__(
        self,
        code_explainer: CodeExplainerService | None = None,
        generation_pipeline: GenerationPipelineService | None = None,
    ) -> None:
        """Initialize the router with explanation and generation services."""

        self._code_explainer = code_explainer or CodeExplainerService()
        self._generation_pipeline = (
            generation_pipeline or GenerationPipelineService()
        )

    def route(
        self,
        *,
        intent: Intent,
        user_message: str,
        context: str | None = None,
    ) -> AssistantResponse:
        """Route a classified request to the appropriate service."""

        if intent == Intent.EXPLAIN:
            response = self._code_explainer.explain(
                user_message=user_message,
                context=context,
            )

            return AssistantResponse(
                content=response,
                execution=None,
                awaiting_feedback=False,
            )

        if intent == Intent.GENERATE:
            result: GenerationResult = self._generation_pipeline.generate(
                user_message=user_message,
            )

            return AssistantResponse(
                content=result.response,
                execution=result.execution,
                awaiting_feedback=result.awaiting_feedback,
            )

        raise ValueError(f"Unsupported intent: {intent!r}")