"""Integration tests for Chroma-backed RAG knowledge retrieval."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from src.config.settings import Settings
from src.services.rag_ingest import RagIngestService
from src.services.rag_retriever import RagRetrieverService
from src.storage.chroma_manager import ChromaManager


class TopicEmbeddingsService:
    """Create deterministic vectors for topic-based Chroma integration tests."""

    def embed_documents(self, documents: Sequence[str]) -> list[list[float]]:
        """Embed documents according to their programming topic."""
        return [self._embed(document) for document in documents]

    def embed_query(self, query: str) -> list[float]:
        """Embed a query using the same deterministic topic mapping."""
        return self._embed(query)

    @staticmethod
    def _embed(text: str) -> list[float]:
        """Map known topics to distinct fixed vectors."""
        normalized_text = text.lower()
        if "sort" in normalized_text:
            return [1.0, 0.0, 0.0]
        if "flask" in normalized_text or "api" in normalized_text:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


@pytest.fixture
def retrieval_components(
    tmp_path: Path,
) -> Iterator[tuple[RagIngestService, RagRetrieverService, ChromaManager]]:
    """Create shared temporary Chroma dependencies and release them after a test."""
    settings = Settings(
        chroma_path=tmp_path / "chroma",
        chunk_size=1_000,
        chunk_overlap=100,
        retrieval_top_k=2,
    )
    chroma_manager = ChromaManager(settings)
    embeddings_service = TopicEmbeddingsService()
    ingest_service = RagIngestService(
        settings=settings,
        chroma_manager=chroma_manager,
        embeddings_service=embeddings_service,  # type: ignore[arg-type]
    )
    retriever_service = RagRetrieverService(
        settings=settings,
        chroma_manager=chroma_manager,
        embeddings_service=embeddings_service,
    )
    try:
        yield ingest_service, retriever_service, chroma_manager
    finally:
        chroma_manager.close()


def test_retrieval_returns_known_programming_knowledge(
    retrieval_components: tuple[RagIngestService, RagRetrieverService, ChromaManager],
) -> None:
    """Known-topic queries should return the nearest persisted programming document."""
    ingest_service, retriever_service, _ = retrieval_components
    ingest_service.ingest_text(
        "Python sorting algorithms include merge sort and quicksort.",
        source="sorting.md",
        language="python",
    )
    ingest_service.ingest_text(
        "Flask APIs define routes and return HTTP responses.",
        source="flask.md",
        language="python",
        framework="flask",
    )
    ingest_service.ingest_text(
        "CSS controls visual presentation in web pages.",
        source="css.md",
        language="css",
    )

    result = retriever_service.retrieve("Which sorting algorithm should I use?")

    assert len(result.documents) == 2
    assert result.documents[0].metadata.source == "sorting.md"
    assert "merge sort" in result.documents[0].content


def test_retrieval_handles_empty_and_low_quality_knowledge_gracefully(
    retrieval_components: tuple[RagIngestService, RagRetrieverService, ChromaManager],
) -> None:
    """Retrieval returns typed results for empty and unrelated knowledge queries."""
    ingest_service, retriever_service, chroma_manager = retrieval_components

    empty_result = retriever_service.retrieve("An unknown topic")
    assert empty_result.documents == []

    ingest_service.ingest_text(
        "Flask APIs define routes and return HTTP responses.",
        source="flask.md",
        language="python",
        framework="flask",
    )
    low_quality_result = retriever_service.retrieve("Explain quantum chemistry")

    assert len(low_quality_result.documents) == 1
    assert low_quality_result.documents[0].metadata.source == "flask.md"
    assert chroma_manager.get_knowledge_collection().count() == 1
