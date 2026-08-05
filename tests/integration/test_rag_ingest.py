"""Integration tests for Chroma-backed programming-document ingestion."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from src.config.settings import Settings
from src.services.rag_ingest import RagIngestService
from src.storage.chroma_manager import ChromaManager


class FakeEmbeddingsService:
    """Deterministic embedding provider used to avoid downloading a model in tests."""

    def __init__(self) -> None:
        self.received_documents: list[str] = []

    def embed_documents(self, documents: list[str]) -> list[list[float]]:
        """Create stable, Chroma-compatible vectors for each input document."""
        self.received_documents = documents
        return [
            [float(index), float(len(document)), 1.0]
            for index, document in enumerate(documents)
        ]


@pytest.fixture
def persistent_chroma_manager(
    tmp_path: Path,
) -> Iterator[tuple[Settings, ChromaManager]]:
    """Create a temporary Chroma manager and reliably release its file handles."""
    settings = Settings(
        chroma_path=tmp_path / "chroma",
        chunk_size=10,
        chunk_overlap=2,
    )
    manager = ChromaManager(settings)
    try:
        yield settings, manager
    finally:
        manager.close()


def test_ingest_file_chunks_embeds_and_persists_programming_knowledge(
    tmp_path: Path,
    persistent_chroma_manager: tuple[Settings, ChromaManager],
) -> None:
    """Ingestion must use shared embeddings and persist standard metadata in Chroma."""
    source_file = tmp_path / "example.py"
    source_file.write_text("abcdefghijklmnopqrstuv", encoding="utf-8")
    settings, chroma_manager = persistent_chroma_manager
    embeddings_service = FakeEmbeddingsService()
    service = RagIngestService(
        settings=settings,
        chroma_manager=chroma_manager,
        embeddings_service=embeddings_service,  # type: ignore[arg-type]
    )

    chunk_count = service.ingest_file(
        source_file,
        language="python",
        framework="streamlit",
        session_id="session-1",
    )
    records = chroma_manager.get_knowledge_collection().get(
        include=["documents", "metadatas", "embeddings"]
    )

    assert chunk_count == 3
    assert embeddings_service.received_documents == [
        "abcdefghij",
        "ijklmnopqr",
        "qrstuv",
    ]
    assert records["documents"] == embeddings_service.received_documents
    assert records["metadatas"] is not None
    assert records["metadatas"][0] == {
        "source": str(source_file),
        "origin": "seed_document",
        "content_type": "programming_document",
        "language": "python",
        "framework": "streamlit",
        "session_id": "session-1",
        "chunk_index": 0,
        "created_at": records["metadatas"][0]["created_at"],
    }
