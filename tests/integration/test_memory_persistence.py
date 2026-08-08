"""Integration tests for conversation memory service."""

from pathlib import Path

from src.config.settings import Settings
from src.models.schemas import ChatMessage
from src.services.embeddings_service import EmbeddingsService
from src.services.memory_service import MemoryService
from src.storage.chroma_manager import ChromaManager


class DeterministicEmbeddings:
    """Provide deterministic vectors without downloading a model."""

    def embed_documents(self, documents: list[str]) -> list[list[float]]:
        """Return deterministic document embeddings."""
        return [[0.1, 0.2, 0.3] for _ in documents]

    def embed_query(self, query: str) -> list[float]:
        """Return a deterministic query embedding."""
        return [0.1, 0.2, 0.3]


def test_save_turn_persists_conversation_memory(tmp_path: Path) -> None:
    """Persist a conversation turn in the memory Chroma collection."""

    settings = Settings(
        chroma_path=tmp_path / "chroma",
        knowledge_collection_name="test_knowledge",
        memory_collection_name="test_memory",
    )

    chroma_manager = ChromaManager(settings)

    try:
        memory_service = MemoryService(
            settings=settings,
            chroma_manager=chroma_manager,
            embeddings_service=DeterministicEmbeddings(),
        )

        message = ChatMessage(
            role="user",
            content="Explain Python decorators.",
            session_id="integration-session",
            created_at="2026-08-08T03:30:00Z",
        )

        memory_service.save_turn(message)

        collection = chroma_manager.get_memory_collection()

        result = collection.get(
            include=["documents", "metadatas"],
        )

        assert result["documents"] == ["Explain Python decorators."]

        metadata = result["metadatas"][0]

        assert metadata["origin"] == "conversation"
        assert metadata["content_type"] == "conversation_turn"
        assert metadata["session_id"] == "integration-session"
        assert metadata["role"] == "user"
    finally:
        chroma_manager.close()