"""The single application boundary for Chroma client and collection access."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import chromadb
from chromadb.api.client import Client
from chromadb.api.models.Collection import Collection
from chromadb.api.types import QueryResult

from src.config.settings import Settings, get_settings


ChromaMetadataValue = str | int


class ChromaManager:
    """Create and manage the persistent Chroma client and its collections."""

    def __init__(self, settings: Settings | None = None) -> None:
        """Initialize the manager without connecting to Chroma until it is needed."""
        self._settings = settings or get_settings()
        self._client: Client | None = None
        self._knowledge_collection: Collection | None = None
        self._memory_collection: Collection | None = None

    def get_knowledge_collection(self) -> Collection:
        """Return the collection containing retrieved programming knowledge."""
        if self._knowledge_collection is None:
            self._knowledge_collection = self._get_client().get_or_create_collection(
                name=self._settings.knowledge_collection_name,
                embedding_function=None,
            )
        return self._knowledge_collection

    def get_memory_collection(self) -> Collection:
        """Return the collection reserved for long-term conversation memory."""
        if self._memory_collection is None:
            self._memory_collection = self._get_client().get_or_create_collection(
                name=self._settings.memory_collection_name,
                embedding_function=None,
            )
        return self._memory_collection

    def reset_knowledge_collection(self) -> None:
        """Delete and recreate the programming knowledge collection."""

        collection_name = self._settings.knowledge_collection_name

        try:
            self._get_client().delete_collection(
                name=collection_name
            )
        except Exception:
            # The collection may not exist yet.
            pass

        self._knowledge_collection = (
            self._get_client().get_or_create_collection(
                name=collection_name,
                embedding_function=None,
            )
        )
    
    def add_documents(
        self,
        *,
        collection: Collection,
        ids: Sequence[str],
        documents: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        metadatas: Sequence[dict[str, ChromaMetadataValue]],
    ) -> None:
        """Add externally embedded documents to a managed Chroma collection."""
        record_count = len(documents)
        if record_count == 0:
            raise ValueError("At least one document is required for Chroma ingestion.")

        if not all(
            len(records) == record_count
            for records in (ids, embeddings, metadatas)
        ):
            raise ValueError(
                "IDs, documents, embeddings, and metadatas must have equal lengths."
            )

        collection.add(
            ids=list(ids),
            documents=list(documents),
            embeddings=[list(embedding) for embedding in embeddings],
            metadatas=list(metadatas),
        )
        
    def get_existing_ids(
        self,
        *,
        collection: Collection,
        ids: Sequence[str],
    ) -> list[str]:
        """Return IDs that already exist in a Chroma collection."""

        if not ids:
            return []

        result = collection.get(
            ids=list(ids),
            include=[],
        )

        return list(result.get("ids", []))

    def query_documents(
        self,
        *,
        collection: Collection,
        query_embedding: Sequence[float],
        top_k: int,
        where: dict[str, str] | None = None,
    ) -> QueryResult:
        """Query a managed collection using an externally generated embedding."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if not query_embedding:
            raise ValueError("A query embedding is required.")

        query_kwargs = {
            "query_embeddings": [list(query_embedding)],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }

        if where is not None:
            query_kwargs["where"] = where

        return collection.query(**query_kwargs)

    def close(self) -> None:
        """Release Chroma resources, including persistent SQLite file handles."""
        if self._client is not None:
            self._client.close()
            self._client = None

        self._knowledge_collection = None
        self._memory_collection = None

    def _get_client(self) -> Client:
        """Create the persistent Chroma client once for this manager instance."""
        if self._client is None:
            self._settings.chroma_path.mkdir(parents=True, exist_ok=True)
            self._client = cast(
                Client,
                chromadb.PersistentClient(path=str(self._settings.chroma_path)),
            )

        return self._client