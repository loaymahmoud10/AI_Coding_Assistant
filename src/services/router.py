"""Route classified coding-assistant requests to the correct service."""

from __future__ import annotations

from src.models.schemas import (
    AssistantResponse,
    GenerationResult,
    Intent,
    RelevanceDecision,
    SourceReference,
)
from src.services.code_explainer import CodeExplainerService
from src.services.generation_pipeline import GenerationPipelineService
from src.services.rag_retriever import RagRetrieverService
from src.services.relevance_evaluator import RelevanceEvaluatorService


class AssistantRouter:
    """Route supported intents to their corresponding application service."""

    def __init__(
        self,
        code_explainer: CodeExplainerService | None = None,
        generation_pipeline: GenerationPipelineService | None = None,
        rag_retriever: RagRetrieverService | None = None,
        relevance_evaluator: RelevanceEvaluatorService | None = None,
    ) -> None:
        """Initialize the router with explanation, generation, and RAG services."""

        self._code_explainer = (
            code_explainer or CodeExplainerService()
        )

        self._generation_pipeline = (
            generation_pipeline
            or GenerationPipelineService()
        )

        self._rag_retriever = (
            rag_retriever or RagRetrieverService()
        )

        self._relevance_evaluator = (
            relevance_evaluator
            or RelevanceEvaluatorService()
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
            return self._route_explain(
                user_message=user_message,
                memory_context=context,
            )

        if intent == Intent.GENERATE:
            result: GenerationResult = (
                self._generation_pipeline.generate(
                    user_message=user_message,
                )
            )

            return AssistantResponse(
                content=result.response,
                execution=result.execution,
                awaiting_feedback=result.awaiting_feedback,
                sources=result.sources,
                repair_attempts=result.repair_attempts,
            )

        raise ValueError(
            f"Unsupported intent: {intent!r}"
        )

    def _route_explain(
        self,
        *,
        user_message: str,
        memory_context: str | None,
    ) -> AssistantResponse:
        """Retrieve relevant knowledge and explain the request."""

        retrieval_result = self._rag_retriever.retrieve(
            user_message
        )

        retrieved_documents = retrieval_result.documents

        sources: list[SourceReference] = []

        # Start with conversation memory as fallback context.
        explanation_context = (
            memory_context.strip()
            if memory_context
            else "No additional context."
        )

        if retrieved_documents:
            retrieved_context = (
                self._build_retrieved_context(
                    retrieved_documents
                )
            )

            relevance = self._relevance_evaluator.evaluate(
                user_message=user_message,
                retrieved_context=retrieved_context,
            )

            if relevance == RelevanceDecision.RELEVANT:
                explanation_context = retrieved_context

                sources = [
                    SourceReference(
                        source=document.metadata.source,
                        chunk_index=document.metadata.chunk_index,
                        distance=document.distance,
                    )
                    for document in retrieved_documents
                ]

        response = self._code_explainer.explain(
            user_message=user_message,
            context=explanation_context,
        )

        return AssistantResponse(
            content=response,
            execution=None,
            awaiting_feedback=False,
            sources=sources,
            repair_attempts=0,
        )

    @staticmethod
    def _build_retrieved_context(
        documents: list,
    ) -> str:
        """Convert retrieved documents into prompt-ready context."""

        if not documents:
            return "No relevant knowledge was found."

        context_parts: list[str] = []

        for index, document in enumerate(
            documents,
            start=1,
        ):
            source = document.metadata.source
            chunk_index = document.metadata.chunk_index

            context_parts.append(
                f"[Source {index}]\n"
                f"File: {source}\n"
                f"Chunk: {chunk_index}\n"
                f"Content:\n{document.content}"
            )

        return "\n\n".join(context_parts)