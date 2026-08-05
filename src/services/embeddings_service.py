"""The single application boundary for HuggingFace embedding generation."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_huggingface import HuggingFaceEmbeddings

from src.config.settings import Settings, get_settings


class EmbeddingsService:
    """Lazily initialize and reuse the configured HuggingFace embedding model."""

    def __init__(self, settings: Settings | None = None) -> None:
        """Configure the service without loading the embedding model yet."""
        self._settings = settings or get_settings()
        self._embeddings: HuggingFaceEmbeddings | None = None

    def embed_documents(self, documents: Sequence[str]) -> list[list[float]]:
        """Generate embeddings for one or more non-empty documents."""
        document_list = list(documents)
        if not document_list:
            raise ValueError("At least one document is required for embedding.")
        if any(not document.strip() for document in document_list):
            raise ValueError("Documents passed for embedding cannot be empty.")

        return self._get_embeddings().embed_documents(document_list)

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding for one non-empty retrieval query."""
        if not query.strip():
            raise ValueError("A non-empty query is required for embedding.")

        return self._get_embeddings().embed_query(query)

    def _get_embeddings(self) -> HuggingFaceEmbeddings:
        """Initialize the configured model once and return the cached instance."""
        if self._embeddings is None:
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self._settings.embedding_model
            )
        return self._embeddings

