"""Orchestrate RAG retrieval, relevance evaluation, and code generation."""

from __future__ import annotations

from src.models.schemas import GenerationResult, RelevanceDecision
from src.services.code_generator import CodeGeneratorService
from src.services.rag_retriever import RagRetrieverService
from src.services.relevance_evaluator import RelevanceEvaluatorService


class GenerationPipelineService:
    """Run the complete RAG-powered code generation workflow."""

    def __init__(
        self,
        rag_retriever: RagRetrieverService | None = None,
        relevance_evaluator: RelevanceEvaluatorService | None = None,
        code_generator: CodeGeneratorService | None = None,
    ) -> None:
        """Initialize the generation pipeline dependencies."""

        self._rag_retriever = rag_retriever or RagRetrieverService()
        self._relevance_evaluator = (
            relevance_evaluator or RelevanceEvaluatorService()
        )
        self._code_generator = code_generator or CodeGeneratorService()

    def generate(
        self,
        user_message: str,
    ) -> GenerationResult:
        """Retrieve, evaluate, and generate a solution."""

        if not user_message.strip():
            raise ValueError("A non-empty user message is required.")

        retrieval_result = self._rag_retriever.retrieve(user_message)

        if not retrieval_result.documents:
            return GenerationResult(
                response=self._learning_request_message(),
                awaiting_feedback=True,
            )

        retrieved_context = self._build_retrieved_context(
            retrieval_result.documents
        )

        relevance = self._relevance_evaluator.evaluate(
            user_message=user_message,
            retrieved_context=retrieved_context,
        )

        if relevance == RelevanceDecision.NOT_RELEVANT:
            return GenerationResult(
                response=self._learning_request_message(),
                awaiting_feedback=True,
            )

        response = self._code_generator.generate(
            user_message=user_message,
            context=retrieved_context,
        )

        return GenerationResult(
            response=response,
            awaiting_feedback=False,
        )

    @staticmethod
    def _build_retrieved_context(documents: list) -> str:
        """Convert retrieved documents into prompt-ready context."""

        return "\n\n".join(
            document.content
            for document in documents
        )

    @staticmethod
    def _learning_request_message() -> str:
        """Return the response requesting a correct solution."""

        return (
            "I couldn't find relevant knowledge for your request. "
            "Could you provide the correct solution or reference so I can "
            "learn it for future interactions?"
        )