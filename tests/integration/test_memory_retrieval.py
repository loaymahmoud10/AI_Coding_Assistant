"""Integration tests for conversation memory retrieval."""

from pathlib import Path

from src.config.settings import Settings
from src.models.schemas import ChatMessage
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


def test_memory_can_save_and_retrieve_current_session(
    tmp_path: Path,
) -> None:
    """Save conversation turns and retrieve them from the same session."""

    settings = Settings(
        chroma_path=tmp_path / "chroma",
        knowledge_collection_name="test_knowledge",
        memory_collection_name="test_memory",
        retrieval_top_k=4,
    )

    chroma_manager = ChromaManager(settings)

    try:
        memory_service = MemoryService(
            settings=settings,
            chroma_manager=chroma_manager,
            embeddings_service=DeterministicEmbeddings(),
        )

        user_message = ChatMessage(
            role="user",
            content="Explain Python decorators.",
            session_id="session-a",
            created_at="2026-08-08T03:00:00Z",
        )

        assistant_message = ChatMessage(
            role="assistant",
            content="Decorators modify or extend function behavior.",
            session_id="session-a",
            created_at="2026-08-08T03:01:00Z",
        )

        memory_service.save_turn(user_message)
        memory_service.save_turn(assistant_message)

        result = memory_service.retrieve_context(
            query="How do Python decorators work?",
            session_id="session-a",
        )

        assert result.query == "How do Python decorators work?"
        assert len(result.messages) == 2

        assert result.messages[0].role == "user"
        assert result.messages[0].content == "Explain Python decorators."

        assert result.messages[1].role == "assistant"
        assert result.messages[1].content == (
            "Decorators modify or extend function behavior."
        )

    finally:
        chroma_manager.close()


def test_memory_does_not_cross_session_boundaries(
    tmp_path: Path,
) -> None:
    """Memory retrieval must not return turns from another session."""

    settings = Settings(
        chroma_path=tmp_path / "chroma",
        knowledge_collection_name="test_knowledge",
        memory_collection_name="test_memory",
        retrieval_top_k=4,
    )

    chroma_manager = ChromaManager(settings)

    try:
        memory_service = MemoryService(
            settings=settings,
            chroma_manager=chroma_manager,
            embeddings_service=DeterministicEmbeddings(),
        )

        session_a_message = ChatMessage(
            role="user",
            content="This belongs to session A.",
            session_id="session-a",
            created_at="2026-08-08T03:00:00Z",
        )

        session_b_message = ChatMessage(
            role="user",
            content="This belongs to session B.",
            session_id="session-b",
            created_at="2026-08-08T03:01:00Z",
        )

        memory_service.save_turn(session_a_message)
        memory_service.save_turn(session_b_message)

        result = memory_service.retrieve_context(
            query="What did we discuss?",
            session_id="session-a",
        )

        assert len(result.messages) == 1
        assert result.messages[0].session_id == "session-a"
        assert result.messages[0].content == "This belongs to session A."

    finally:
        chroma_manager.close()