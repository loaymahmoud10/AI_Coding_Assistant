"""Unit tests for the RAG knowledge retriever."""

from __future__ import annotations
import pytest
from typing import Any
from unittest.mock import Mock

from src.config.settings import Settings
from src.services.rag_retriever import RagRetrieverService
from src.utils.helpers import create_chroma_metadata


class FakeEmbeddingsProvider:
    """Capture query embedding requests without loading a HuggingFace model."""

    def __init__(self) -> None:
        self.received_query: str | None = None

    def embed_query(self, query: str) -> list[float]:
        """Return a deterministic query vector."""
        self.received_query = query
        return [0.1, 0.2, 0.3]


class FakeKnowledgeStore:
    """Capture Chroma-manager calls without constructing a Chroma client."""

    def __init__(self, query_result: dict[str, Any]) -> None:
        self.collection = object()
        self.query_result = query_result
        self.query_arguments: dict[str, Any] | None = None

    def get_knowledge_collection(self) -> object:
        """Return a stable stand-in for the knowledge collection."""
        return self.collection

    def query_documents(self, **kwargs: Any) -> dict[str, Any]:
        """Capture retrieval arguments and return the configured result."""
        self.query_arguments = kwargs
        return self.query_result


def test_retrieve_embeds_query_uses_configured_top_k_and_normalizes_results() -> None:
    """The retriever must delegate embedding and storage before returning models."""
    metadata = create_chroma_metadata(
        source="sorting.md",
        origin="seed_document",
        content_type="programming_document",
        language="python",
        framework="unknown",
        session_id="global",
    )
    store = FakeKnowledgeStore(
        {
            "ids": [["document-1"]],
            "documents": [["Use merge sort for predictable complexity."]],
            "metadatas": [[metadata]],
            "distances": [[0.125]],
        }
    )
    embeddings = FakeEmbeddingsProvider()
    settings = Settings(retrieval_top_k=2)
    retriever = RagRetrieverService(
        settings=settings,
        chroma_manager=store,  # type: ignore[arg-type]
        embeddings_service=embeddings,  # type: ignore[arg-type]
    )

    result = retriever.retrieve("How should I sort a Python list?")

    assert embeddings.received_query == "How should I sort a Python list?"
    assert store.query_arguments == {
        "collection": store.collection,
        "query_embedding": [0.1, 0.2, 0.3],
        "top_k": 2,
    }
    assert result.query == "How should I sort a Python list?"
    assert result.documents[0].document_id == "document-1"
    assert result.documents[0].metadata.language == "python"
    assert result.documents[0].distance == 0.125


def test_retrieve_returns_an_empty_typed_result_for_empty_chroma_matches() -> None:
    """Empty Chroma result sets must not leak raw dictionaries or raise errors."""
    store = FakeKnowledgeStore(
        {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }
    )
    retriever = RagRetrieverService(
        settings=Settings(),
        chroma_manager=store,  # type: ignore[arg-type]
        embeddings_service=FakeEmbeddingsProvider(),  # type: ignore[arg-type]
    )

    result = retriever.retrieve("An unrelated topic")

    assert result.documents == []

def test_retrieve_rejects_empty_query() -> None:
    """Empty retrieval queries should be rejected."""

    embeddings_service = Mock()
    chroma_manager = Mock()

    service = RagRetrieverService(
        chroma_manager=chroma_manager,
        embeddings_service=embeddings_service,
    )

    with pytest.raises(
        ValueError,
        match="A non-empty retrieval query is required.",
    ):
        service.retrieve("   ")

    embeddings_service.embed_query.assert_not_called()
    chroma_manager.query_documents.assert_not_called()


def test_retrieve_normalizes_query_before_embedding() -> None:
    """Retrieval should strip surrounding whitespace from the query."""

    embeddings_service = Mock()
    embeddings_service.embed_query.return_value = [0.1, 0.2]

    chroma_manager = Mock()
    chroma_manager.get_knowledge_collection.return_value = Mock()
    chroma_manager.query_documents.return_value = {
        "ids": [["doc-1"]],
        "documents": [["Python example"]],
        "metadatas": [[
            {
                "source": "test",
                "origin": "knowledge_base",
                "content_type": "code",
                "language": "python",
                "framework": "none",
                "session_id": "global",
                "created_at": "2026-08-08T00:00:00Z",
                "chunk_index": 0,
            }
        ]],
        "distances": [[0.1]],
    }

    settings = Mock()
    settings.retrieval_top_k = 3

    service = RagRetrieverService(
        settings=settings,
        chroma_manager=chroma_manager,
        embeddings_service=embeddings_service,
    )

    result = service.retrieve(
        "   Write a Python function.   "
    )

    assert result.query == "Write a Python function."

    embeddings_service.embed_query.assert_called_once_with(
        "Write a Python function."
    )