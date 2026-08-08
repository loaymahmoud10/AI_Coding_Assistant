"""Unit tests for the RAG-powered generation pipeline."""

from unittest.mock import Mock

import pytest

from src.models.schemas import (
    ChromaMetadata,
    RelevanceDecision,
    RetrievedDocument,
    RetrievalResult,
)
from src.services.generation_pipeline import GenerationPipelineService


def _retrieved_document(content: str) -> RetrievedDocument:
    """Create a minimal retrieved document for pipeline tests."""

    return RetrievedDocument(
        document_id="doc-1",
        content=content,
        metadata=ChromaMetadata(
            source="test",
            origin="knowledge_base",
            content_type="code",
            language="python",
            framework="none",
            session_id="global",
            created_at="2026-08-08T00:00:00Z",
            chunk_index=0,
        ),
    )


def test_relevant_context_reaches_code_generator() -> None:
    """Relevant retrieved knowledge should be passed to generation."""

    rag_retriever = Mock()
    rag_retriever.retrieve.return_value = RetrievalResult(
        query="Write a FastAPI endpoint.",
        documents=[
            _retrieved_document("FastAPI endpoint example.")
        ],
    )

    relevance_evaluator = Mock()
    relevance_evaluator.evaluate.return_value = RelevanceDecision.RELEVANT

    code_generator = Mock()
    code_generator.generate.return_value = "generated code"

    service = GenerationPipelineService(
        rag_retriever=rag_retriever,
        relevance_evaluator=relevance_evaluator,
        code_generator=code_generator,
    )

    result = service.generate("Write a FastAPI endpoint.")

    assert result.response == "generated code"
    assert result.awaiting_feedback is False

    rag_retriever.retrieve.assert_called_once_with(
        "Write a FastAPI endpoint."
    )

    relevance_evaluator.evaluate.assert_called_once_with(
        user_message="Write a FastAPI endpoint.",
        retrieved_context="FastAPI endpoint example.",
    )

    code_generator.generate.assert_called_once_with(
        user_message="Write a FastAPI endpoint.",
        context="FastAPI endpoint example.",
    )


def test_not_relevant_context_does_not_reach_code_generator() -> None:
    """Irrelevant knowledge should prevent code generation."""

    rag_retriever = Mock()
    rag_retriever.retrieve.return_value = RetrievalResult(
        query="Create a React application.",
        documents=[
            _retrieved_document("Python file-system utilities.")
        ],
    )

    relevance_evaluator = Mock()
    relevance_evaluator.evaluate.return_value = (
        RelevanceDecision.NOT_RELEVANT
    )

    code_generator = Mock()

    service = GenerationPipelineService(
        rag_retriever=rag_retriever,
        relevance_evaluator=relevance_evaluator,
        code_generator=code_generator,
    )

    result = service.generate("Create a React application.")

    assert "couldn't find relevant knowledge" in result.response
    assert result.awaiting_feedback is True

    code_generator.generate.assert_not_called()


def test_empty_retrieval_does_not_call_relevance_evaluator() -> None:
    """No retrieved documents should trigger the learning response."""

    rag_retriever = Mock()
    rag_retriever.retrieve.return_value = RetrievalResult(
        query="Create a Rust application.",
        documents=[],
    )

    relevance_evaluator = Mock()
    code_generator = Mock()

    service = GenerationPipelineService(
        rag_retriever=rag_retriever,
        relevance_evaluator=relevance_evaluator,
        code_generator=code_generator,
    )

    result = service.generate("Create a Rust application.")

    assert "couldn't find relevant knowledge" in result.response
    assert result.awaiting_feedback is True

    relevance_evaluator.evaluate.assert_not_called()
    code_generator.generate.assert_not_called()


def test_empty_user_message_is_rejected() -> None:
    """The pipeline should reject an empty request."""

    rag_retriever = Mock()

    service = GenerationPipelineService(
        rag_retriever=rag_retriever,
    )

    with pytest.raises(
        ValueError,
        match="A non-empty user message is required.",
    ):
        service.generate("   ")

    rag_retriever.retrieve.assert_not_called()