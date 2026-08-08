"""Programming-document ingestion for the Chroma knowledge collection."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from src.config.settings import Settings, get_settings
from src.services.embeddings_service import EmbeddingsService
from src.storage.chroma_manager import ChromaManager
from src.utils.helpers import create_chroma_metadata


class RagIngestService:
    """Chunk, embed, and persist programming knowledge through shared services."""

    def __init__(
        self,
        settings: Settings | None = None,
        chroma_manager: ChromaManager | None = None,
        embeddings_service: EmbeddingsService | None = None,
    ) -> None:
        """Build the ingestion service with reusable dependency boundaries."""

        self._settings = settings or get_settings()

        self._chroma_manager = (
            chroma_manager or ChromaManager(self._settings)
        )

        self._embeddings_service = (
            embeddings_service
            or EmbeddingsService(self._settings)
        )

    def ingest_file(
        self,
        file_path: Path,
        *,
        origin: str = "seed_document",
        content_type: str = "programming_document",
        language: str = "unknown",
        framework: str = "unknown",
        session_id: str = "global",
    ) -> int:
        """Load a UTF-8 programming document and add its chunks to Chroma."""

        if not file_path.is_file():
            raise FileNotFoundError(
                f"Document does not exist: {file_path}"
            )

        return self.ingest_text(
            file_path.read_text(encoding="utf-8"),
            source=str(file_path),
            origin=origin,
            content_type=content_type,
            language=language,
            framework=framework,
            session_id=session_id,
        )

    def ingest_text(
        self,
        content: str,
        *,
        source: str,
        origin: str = "seed_document",
        content_type: str = "programming_document",
        language: str = "unknown",
        framework: str = "unknown",
        session_id: str = "global",
    ) -> int:
        """Chunk, embed, and add one programming document to Chroma."""

        chunks = self._chunk_document(content)

        embeddings = self._embeddings_service.embed_documents(
            chunks
        )

        metadatas = [
            create_chroma_metadata(
                source=source,
                origin=origin,
                content_type=content_type,
                language=language,
                framework=framework,
                session_id=session_id,
                chunk_index=index,
            )
            for index in range(len(chunks))
        ]

        ids = [
            str(uuid4())
            for _ in chunks
        ]

        self._chroma_manager.add_documents(
            collection=(
                self._chroma_manager.get_knowledge_collection()
            ),
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        return len(chunks)

    def _chunk_document(
        self,
        content: str,
    ) -> list[str]:
        """Split a non-empty document using configured size and overlap."""

        normalized_content = content.strip()

        if not normalized_content:
            raise ValueError(
                "Document content cannot be empty."
            )

        chunk_size = self._settings.chunk_size
        chunk_overlap = self._settings.chunk_overlap

        if chunk_size <= 0:
            raise ValueError(
                "Chunk size must be greater than zero."
            )

        if chunk_overlap < 0:
            raise ValueError(
                "Chunk overlap cannot be negative."
            )

        if chunk_overlap >= chunk_size:
            raise ValueError(
                "Chunk overlap must be smaller than chunk size."
            )

        chunks: list[str] = []
        start = 0

        while start < len(normalized_content):
            end = min(
                start + chunk_size,
                len(normalized_content),
            )

            chunks.append(
                normalized_content[start:end]
            )

            if end == len(normalized_content):
                break

            start = end - chunk_overlap

        return chunks