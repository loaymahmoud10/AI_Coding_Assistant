"""Orchestrate Python-only RAG retrieval, generation, and execution."""

from __future__ import annotations

import re

from src.models.schemas import GenerationResult, RelevanceDecision
from src.services.code_execution_service import CodeExecutionService
from src.services.code_extractor import CodeExtractorService
from src.services.code_generator import CodeGeneratorService
from src.services.rag_retriever import RagRetrieverService
from src.services.relevance_evaluator import RelevanceEvaluatorService


class GenerationPipelineService:
    """Run the complete Python-only RAG code generation workflow."""

    SUPPORTED_LANGUAGE = "python"

    _NON_PYTHON_LANGUAGES = {
        "rust",
        "javascript",
        "typescript",
        "java",
        "c",
        "c++",
        "cpp",
        "c#",
        "csharp",
        "go",
        "golang",
        "kotlin",
        "swift",
        "php",
        "ruby",
        "scala",
        "dart",
    }

    def __init__(
        self,
        rag_retriever: RagRetrieverService | None = None,
        relevance_evaluator: RelevanceEvaluatorService | None = None,
        code_generator: CodeGeneratorService | None = None,
        code_executor: CodeExecutionService | None = None,
        code_extractor: CodeExtractorService | None = None,
    ) -> None:
        """Initialize the generation pipeline dependencies."""

        self._rag_retriever = (
            rag_retriever or RagRetrieverService()
        )

        self._relevance_evaluator = (
            relevance_evaluator
            or RelevanceEvaluatorService()
        )

        self._code_generator = (
            code_generator or CodeGeneratorService()
        )

        self._code_executor = (
            code_executor or CodeExecutionService()
        )

        self._code_extractor = (
            code_extractor or CodeExtractorService()
        )

    def generate(
        self,
        user_message: str,
    ) -> GenerationResult:
        """Generate and execute a Python solution."""

        if not user_message.strip():
            raise ValueError(
                "A non-empty user message is required."
            )

        normalized_message = user_message.strip()

        unsupported_language = (
            self._detect_unsupported_language(
                normalized_message
            )
        )

        if unsupported_language is not None:
            return self._unsupported_language_result(
                unsupported_language
            )

        retrieved_context = self._retrieve_optional_context(
            normalized_message
        )

        generated_response = self._code_generator.generate(
            user_message=normalized_message,
            context=retrieved_context,
        )

        extracted_code = (
            self._code_extractor.extract_with_language(
                generated_response
            )
        )

        if extracted_code.language not in {
            "python",
            "py",
            "unknown",
        }:
            return self._unsupported_language_result(
                extracted_code.language
            )

        execution_result = self._code_executor.execute(
            extracted_code.code,
            language="python",
        )

        return GenerationResult(
            response=generated_response,
            execution=execution_result,
            awaiting_feedback=False,
        )

    def _retrieve_optional_context(
        self,
        user_message: str,
    ) -> str:
        """Retrieve relevant context when available."""

        retrieval_result = self._rag_retriever.retrieve(
            user_message
        )

        if not retrieval_result.documents:
            return "No relevant knowledge was found."

        retrieved_context = self._build_retrieved_context(
            retrieval_result.documents
        )

        relevance = self._relevance_evaluator.evaluate(
            user_message=user_message,
            retrieved_context=retrieved_context,
        )

        if relevance == RelevanceDecision.RELEVANT:
            return retrieved_context

        return "No relevant knowledge was found."

    @classmethod
    def _detect_unsupported_language(
        cls,
        user_message: str,
    ) -> str | None:
        """Detect an explicitly requested non-Python language."""

        normalized_message = user_message.lower()

        for language in cls._NON_PYTHON_LANGUAGES:
            pattern = rf"\b{re.escape(language)}\b"

            if re.search(pattern, normalized_message):
                return language

        return None

    @staticmethod
    def _unsupported_language_result(
        language: str,
    ) -> GenerationResult:
        """Return the response for an unsupported language request."""

        return GenerationResult(
            response=(
                "This AI coding assistant currently supports "
                f"Python only. The requested language "
                f"({language}) is not supported."
            ),
            execution=None,
            awaiting_feedback=False,
        )

    @staticmethod
    def _build_retrieved_context(
        documents: list,
    ) -> str:
        """Convert retrieved documents into prompt-ready context."""

        return "\n\n".join(
            document.content
            for document in documents
        )