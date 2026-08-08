"""Unit tests for conversation memory service."""

from unittest.mock import Mock

import pytest

from src.models.schemas import ChatMessage
from src.services.memory_service import MemoryService


def test_save_turn_embeds_and_stores_message() -> None:
    """Save one conversation turn using the injected dependencies."""

    embeddings_service = Mock()
    embeddings_service.embed_documents.return_value = [[0.1, 0.2, 0.3]]

    chroma_manager = Mock()
    collection = Mock()
    chroma_manager.get_memory_collection.return_value = collection

    service = MemoryService(
        chroma_manager=chroma_manager,
        embeddings_service=embeddings_service,
    )

    message = ChatMessage(
        role="user",
        content="Explain Python decorators.",
        session_id="session-123",
        created_at="2026-08-08T03:00:00Z",
    )

    service.save_turn(message)

    embeddings_service.embed_documents.assert_called_once_with(
        ["Explain Python decorators."]
    )

    chroma_manager.get_memory_collection.assert_called_once_with()

    chroma_manager.add_documents.assert_called_once()

    call_kwargs = chroma_manager.add_documents.call_args.kwargs

    assert call_kwargs["collection"] is collection
    assert call_kwargs["documents"] == ["Explain Python decorators."]
    assert call_kwargs["embeddings"] == [[0.1, 0.2, 0.3]]

    metadata = call_kwargs["metadatas"][0]

    assert metadata["origin"] == "conversation"
    assert metadata["content_type"] == "conversation_turn"
    assert metadata["session_id"] == "session-123"
    assert metadata["role"] == "user"


def test_save_turn_preserves_assistant_role() -> None:
    """Save an assistant turn with the correct role metadata."""

    embeddings_service = Mock()
    embeddings_service.embed_documents.return_value = [[0.4, 0.5, 0.6]]

    chroma_manager = Mock()
    chroma_manager.get_memory_collection.return_value = Mock()

    service = MemoryService(
        chroma_manager=chroma_manager,
        embeddings_service=embeddings_service,
    )

    message = ChatMessage(
        role="assistant",
        content="Decorators allow you to modify or extend function behavior.",
        session_id="session-456",
        created_at="2026-08-08T03:10:00Z",
    )

    service.save_turn(message)

    metadata = chroma_manager.add_documents.call_args.kwargs["metadatas"][0]

    assert metadata["role"] == "assistant"
    assert metadata["session_id"] == "session-456"


def test_save_turn_rejects_empty_content() -> None:
    """Do not store a conversation turn with empty content."""

    embeddings_service = Mock()
    embeddings_service.embed_documents.side_effect = ValueError(
        "Documents passed for embedding cannot be empty."
    )

    chroma_manager = Mock()

    service = MemoryService(
        chroma_manager=chroma_manager,
        embeddings_service=embeddings_service,
    )

    message = ChatMessage(
        role="user",
        content="   ",
        session_id="session-789",
        created_at="2026-08-08T03:20:00Z",
    )

    with pytest.raises(ValueError, match="cannot be empty"):
        service.save_turn(message)

    chroma_manager.add_documents.assert_not_called()

def test_retrieve_context_embeds_query_and_filters_session() -> None:
    """Retrieve memory using the query embedding and current session."""

    embeddings_service = Mock()
    embeddings_service.embed_query.return_value = [0.1, 0.2, 0.3]

    chroma_manager = Mock()
    collection = Mock()
    chroma_manager.get_memory_collection.return_value = collection

    chroma_manager.query_documents.return_value = {
        "documents": [
            [
                "Explain Python decorators.",
                "Decorators modify function behavior.",
            ]
        ],
        "metadatas": [
            [
                {
                    "role": "user",
                    "session_id": "session-123",
                    "created_at": "2026-08-08T03:00:00Z",
                },
                {
                    "role": "assistant",
                    "session_id": "session-123",
                    "created_at": "2026-08-08T03:01:00Z",
                },
            ]
        ],
        "distances": [[0.1, 0.2]],
    }

    service = MemoryService(
        chroma_manager=chroma_manager,
        embeddings_service=embeddings_service,
    )

    result = service.retrieve_context(
        query="How do decorators work?",
        session_id="session-123",
    )

    embeddings_service.embed_query.assert_called_once_with(
        "How do decorators work?"
    )

    chroma_manager.get_memory_collection.assert_called_once_with()

    chroma_manager.query_documents.assert_called_once_with(
        collection=collection,
        query_embedding=[0.1, 0.2, 0.3],
        top_k=4,
        where={"session_id": "session-123"},
    )

    assert result.query == "How do decorators work?"
    assert len(result.messages) == 2

    assert result.messages[0].role == "user"
    assert result.messages[0].content == "Explain Python decorators."
    assert result.messages[0].session_id == "session-123"

    assert result.messages[1].role == "assistant"
    assert result.messages[1].content == (
        "Decorators modify function behavior."
    )

def test_retrieve_context_returns_empty_result_when_no_memory_exists() -> None:
    """Return an empty memory result when Chroma has no matching records."""

    embeddings_service = Mock()
    embeddings_service.embed_query.return_value = [0.1, 0.2, 0.3]

    chroma_manager = Mock()
    chroma_manager.get_memory_collection.return_value = Mock()
    chroma_manager.query_documents.return_value = {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]],
    }

    service = MemoryService(
        chroma_manager=chroma_manager,
        embeddings_service=embeddings_service,
    )

    result = service.retrieve_context(
        query="Explain something unrelated.",
        session_id="session-123",
    )

    assert result.query == "Explain something unrelated."
    assert result.messages == []

    chroma_manager.query_documents.assert_called_once()