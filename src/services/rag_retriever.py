"""Knowledge retrieval from Chroma for future RAG generation requests."""

from __future__ import annotations

from typing import Protocol

from chromadb.api.models.Collection import Collection
from chromadb.api.types import QueryResult

from src.config.settings import Settings, get_settings
from src.models.schemas import (
    ChromaMetadata,
    RetrievedDocument,
    RetrievalResult,
)
from src.services.embeddings_service import EmbeddingsService
from src.storage.chroma_manager import ChromaManager


class EmbeddingsProvider(Protocol):
    """Describe the query-embedding capability required by retrieval."""

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding for a retrieval query."""


class KnowledgeStore(Protocol):
    """Describe the Chroma operations required by knowledge retrieval."""

    def get_knowledge_collection(self) -> Collection:
        """Return the programming-knowledge collection."""

    def query_documents(
        self,
        *,
        collection: Collection,
        query_embedding: list[float],
        top_k: int,
    ) -> QueryResult:
        """Query programming knowledge with an externally generated vector."""


class RagRetrieverService:
    """Embed a query, retrieve configured Top-K knowledge, and normalize it."""

    def __init__(
        self,
        settings: Settings | None = None,
        chroma_manager: KnowledgeStore | None = None,
        embeddings_service: EmbeddingsProvider | None = None,
    ) -> None:
        """Build the retriever with shared storage and embedding boundaries."""

        self._settings = settings or get_settings()

        self._chroma_manager = (
            chroma_manager
            or ChromaManager(self._settings)
        )

        self._embeddings_service = (
            embeddings_service
            or EmbeddingsService(self._settings)
        )

    def retrieve(
        self,
        query: str,
    ) -> RetrievalResult:
        """Retrieve programming knowledge for a non-empty user query."""

        normalized_query = query.strip()

        if not normalized_query:
            raise ValueError(
                "A non-empty retrieval query is required."
            )

        query_embedding = self._embeddings_service.embed_query(
            normalized_query
        )

        collection = (
            self._chroma_manager.get_knowledge_collection()
        )

        raw_result = self._chroma_manager.query_documents(
            collection=collection,
            query_embedding=query_embedding,
            top_k=self._settings.retrieval_top_k,
        )

        return RetrievalResult(
            query=normalized_query,
            documents=self._normalize_documents(raw_result),
        )

    @staticmethod
    def _normalize_documents(
        raw_result: QueryResult,
    ) -> list[RetrievedDocument]:
        """Convert the first Chroma query result set into typed documents."""

        ids = raw_result.get("ids", [[]])
        documents = raw_result.get("documents") or [[]]
        metadatas = raw_result.get("metadatas") or [[]]
        distances = raw_result.get("distances") or [[]]

        if not ids or not ids[0]:
            return []

        normalized_documents: list[RetrievedDocument] = []

        for index, document_id in enumerate(ids[0]):
            content = (
                documents[0][index]
                if len(documents[0]) > index
                else None
            )

            metadata = (
                metadatas[0][index]
                if len(metadatas[0]) > index
                else None
            )

            distance = (
                distances[0][index]
                if len(distances[0]) > index
                else None
            )

            if content is None or metadata is None:
                continue

            normalized_documents.append(
                RetrievedDocument(
                    document_id=document_id,
                    content=content,
                    metadata=ChromaMetadata.model_validate(
                        metadata
                    ),
                    distance=distance,
                )
            )

        return normalized_documents