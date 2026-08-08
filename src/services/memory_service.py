"""Long-term semantic conversation memory."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from chromadb.api.models.Collection import Collection
from chromadb.api.types import QueryResult

from src.config.settings import Settings, get_settings
from src.models.schemas import (
    ChatMessage,
    MemoryRetrievalResult,
)
from src.services.embeddings_service import EmbeddingsService
from src.storage.chroma_manager import ChromaManager
from src.utils.helpers import create_chroma_metadata


class EmbeddingsProvider(Protocol):
    """Describe the embedding capability required by memory."""

    def embed_documents(self, documents: list[str]) -> list[list[float]]:
        """Generate embeddings for stored conversation content."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding for a memory query."""
        ...


class MemoryStore(Protocol):
    """Describe the Chroma operations required by memory."""

    def get_memory_collection(self) -> Collection:
        """Return the conversation-memory collection."""
        ...

    def add_documents(
        self,
        *,
        collection: Collection,
        ids: Sequence[str],
        documents: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        metadatas: Sequence[dict[str, str | int]],
    ) -> None:
        """Store embedded conversation records."""
        ...

    def query_documents(
        self,
        *,
        collection: Collection,
        query_embedding: Sequence[float],
        top_k: int,
        where: dict[str, str] | None = None,
    ) -> QueryResult:
        """Query conversation memory with an optional metadata filter."""
        ...


class MemoryService:
    """Store and retrieve long-term semantic conversation memory."""

    def __init__(
        self,
        settings: Settings | None = None,
        chroma_manager: MemoryStore | None = None,
        embeddings_service: EmbeddingsProvider | None = None,
    ) -> None:
        """Initialize the shared memory service."""

        self._settings = settings or get_settings()
        self._chroma_manager = chroma_manager or ChromaManager(self._settings)
        self._embeddings_service = (
            embeddings_service or EmbeddingsService(self._settings)
        )

    def save_turn(self, message: ChatMessage) -> None:
        """Store one conversation turn in long-term semantic memory."""

        embeddings = self._embeddings_service.embed_documents(
            [message.content]
        )

        metadata = create_chroma_metadata(
            source=f"conversation:{message.session_id}",
            origin="conversation",
            content_type="conversation_turn",
            session_id=message.session_id,
            role=message.role,
        )

        collection = self._chroma_manager.get_memory_collection()

        self._chroma_manager.add_documents(
            collection=collection,
            ids=[
                f"{message.session_id}:{message.created_at}:{message.role}"
            ],
            documents=[message.content],
            embeddings=embeddings,
            metadatas=[metadata],
        )

    def retrieve_context(
        self,
        *,
        query: str,
        session_id: str,
    ) -> MemoryRetrievalResult:
        """Retrieve relevant conversation turns from the current session."""

        query_embedding = self._embeddings_service.embed_query(query)

        collection = self._chroma_manager.get_memory_collection()

        raw_result = self._chroma_manager.query_documents(
            collection=collection,
            query_embedding=query_embedding,
            top_k=self._settings.retrieval_top_k,
            where={"session_id": session_id},
        )

        return MemoryRetrievalResult(
            query=query,
            messages=self._normalize_messages(raw_result),
        )

    @staticmethod
    def _normalize_messages(
        raw_result: QueryResult,
    ) -> list[ChatMessage]:
        """Convert Chroma memory records into typed conversation messages."""

        documents = raw_result.get("documents") or [[]]
        metadatas = raw_result.get("metadatas") or [[]]

        if not documents or not documents[0]:
            return []

        messages: list[ChatMessage] = []

        for index, content in enumerate(documents[0]):
            if content is None:
                continue

            metadata = (
                metadatas[0][index]
                if len(metadatas[0]) > index
                else None
            )

            if metadata is None:
                continue

            role = metadata.get("role")
            session_id = metadata.get("session_id")
            created_at = metadata.get("created_at")

            if not all(
                isinstance(value, str)
                for value in (role, session_id, created_at)
            ):
                continue

            messages.append(
                ChatMessage(
                    role=role,
                    content=content,
                    session_id=session_id,
                    created_at=created_at,
                )
            )

        return messages