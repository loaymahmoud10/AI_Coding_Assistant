"""Orchestrate Python-only RAG retrieval, generation, repair, and execution."""

from __future__ import annotations

import re

from src.models.schemas import (
    ExecutionStatus,
    GenerationResult,
    RelevanceDecision,
    SourceReference,
)
from src.services.code_execution_service import CodeExecutionService
from src.services.code_extractor import CodeExtractorService
from src.services.code_generator import CodeGeneratorService
from src.services.code_repair import CodeRepairService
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
        code_repair: CodeRepairService | None = None,
        max_repair_attempts: int = 2,
    ) -> None:
        """Initialize the generation pipeline dependencies."""

        if max_repair_attempts < 0:
            raise ValueError(
                "Maximum repair attempts cannot be negative."
            )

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

        self._code_repair = (
            code_repair or CodeRepairService()
        )

        self._max_repair_attempts = max_repair_attempts

    def generate(
        self,
        user_message: str,
    ) -> GenerationResult:
        """Generate, execute, and automatically repair Python code."""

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

        # Retrieve knowledge once and preserve the documents
        # so their source metadata can be returned to the UI.
        retrieval_result = self._rag_retriever.retrieve(
            normalized_message
        )
        
        print("DEBUG RETRIEVAL RESULT:", retrieval_result)
        
        retrieved_documents = retrieval_result.documents

        retrieved_context = "No relevant knowledge was found."

        sources: list[SourceReference] = [
            SourceReference(
                source=document.metadata.source,
                chunk_index=document.metadata.chunk_index,
                distance=document.distance,
            )
            for document in retrieved_documents
        ]

        if retrieved_documents:
            candidate_context = self._build_retrieved_context(
                retrieved_documents
            )

            relevance = self._relevance_evaluator.evaluate(
                user_message=normalized_message,
                retrieved_context=candidate_context,
            )

            # Temporary debugging output.
            print(
                "Retrieved documents:",
                len(retrieved_documents),
            )

            print(
                "Retrieved sources:",
                [
                    (
                        document.metadata.source,
                        document.metadata.chunk_index,
                    )
                    for document in retrieved_documents
                ],
            )

            print(
                "Relevance decision:",
                relevance,
            )

            # Only use retrieved knowledge for generation when
            # the relevance evaluator considers it relevant.
            if relevance == RelevanceDecision.RELEVANT:
                retrieved_context = candidate_context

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
            language=self.SUPPORTED_LANGUAGE,
        )

        repair_attempts = 0

        while (
            execution_result.status
            == ExecutionStatus.RUNTIME_ERROR
            and repair_attempts < self._max_repair_attempts
        ):
            repair_attempts += 1

            repaired_response = self._code_repair.repair(
                user_message=normalized_message,
                code=extracted_code.code,
                error=execution_result.stderr,
                context=retrieved_context,
            )

            extracted_code = (
                self._code_extractor.extract_with_language(
                    repaired_response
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

            generated_response = repaired_response

            execution_result = self._code_executor.execute(
                extracted_code.code,
                language=self.SUPPORTED_LANGUAGE,
            )

        return GenerationResult(
            response=generated_response,
            execution=execution_result,
            awaiting_feedback=False,
            sources=sources,
            repair_attempts=repair_attempts,
        )

    @classmethod
    def _detect_unsupported_language(
        cls,
        user_message: str,
    ) -> str | None:
        """Detect an explicitly requested non-Python language."""

        normalized_message = user_message.lower()

        for language in cls._NON_PYTHON_LANGUAGES:
            pattern = rf"\b{re.escape(language)}\b"

            if re.search(
                pattern,
                normalized_message,
            ):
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
            sources=[],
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