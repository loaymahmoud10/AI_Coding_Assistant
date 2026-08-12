"""Unit tests for the RAG ingestion service."""

from unittest.mock import Mock

import pytest

from src.services.rag_ingest import RagIngestService

def _create_service(
    *,
    chunk_size: int = 100,
    chunk_overlap: int = 20,
) -> RagIngestService:
    """Create an ingestion service with mocked dependencies."""

    settings = Mock()
    settings.chunk_size = chunk_size
    settings.chunk_overlap = chunk_overlap

    chroma_manager = Mock()
    embeddings_service = Mock()

    embeddings_service.embed_documents.return_value = [
        [0.1, 0.2],
    ]

    return RagIngestService(
        settings=settings,
        chroma_manager=chroma_manager,
        embeddings_service=embeddings_service,
    )


def test_rejects_empty_document() -> None:
    """Empty documents should be rejected."""

    service = _create_service()

    with pytest.raises(
        ValueError,
        match="Document content cannot be empty.",
    ):
        service._chunk_document("   ")


def test_rejects_invalid_chunk_size() -> None:
    """Invalid chunk sizes should be rejected."""

    service = _create_service(
        chunk_size=0,
        chunk_overlap=0,
    )

    with pytest.raises(
        ValueError,
        match="Chunk size must be greater than zero.",
    ):
        service._chunk_document(
            "Some programming knowledge."
        )


def test_rejects_negative_chunk_overlap() -> None:
    """Negative chunk overlap should be rejected."""

    service = _create_service(
        chunk_size=100,
        chunk_overlap=-1,
    )

    with pytest.raises(
        ValueError,
        match="Chunk overlap cannot be negative.",
    ):
        service._chunk_document(
            "Some programming knowledge."
        )


def test_rejects_overlap_equal_to_chunk_size() -> None:
    """Chunk overlap must be smaller than chunk size."""

    service = _create_service(
        chunk_size=100,
        chunk_overlap=100,
    )

    with pytest.raises(
        ValueError,
        match="Chunk overlap must be smaller than chunk size.",
    ):
        service._chunk_document(
            "Some programming knowledge."
        )


def test_chunks_document_with_overlap() -> None:
    """Documents should be split using the configured overlap."""

    service = _create_service(
        chunk_size=10,
        chunk_overlap=2,
    )

    content = "abcdefghijklmnopqrst"

    chunks = service._chunk_document(content)

    assert chunks == [
        "abcdefghij",
        "ijklmnopqr",
        "qrst",
    ]


def test_ingest_text_embeds_and_stores_chunks() -> None:
    """Ingested chunks should be embedded and stored in Chroma."""

    settings = Mock()
    settings.chunk_size = 100
    settings.chunk_overlap = 20

    chroma_manager = Mock()
    embeddings_service = Mock()

    embeddings_service.embed_documents.return_value = [
        [0.1, 0.2],
    ]

    service = RagIngestService(
        settings=settings,
        chroma_manager=chroma_manager,
        embeddings_service=embeddings_service,
    )

    result = service.ingest_text(
        "Python programming example.",
        source="test",
        language="python",
        framework="none",
    )

    assert result == 1

    embeddings_service.embed_documents.assert_called_once_with(
        ["Python programming example."]
    )

    chroma_manager.add_documents.assert_called_once()

    call = chroma_manager.add_documents.call_args

    assert call.kwargs["ids"]
    assert call.kwargs["documents"] == [
        "Python programming example."
    ]
    assert call.kwargs["embeddings"] == [
        [0.1, 0.2],
    ]

    assert len(call.kwargs["metadatas"]) == 1

    metadata = call.kwargs["metadatas"][0]

    assert metadata["source"] == "test"
    assert metadata["origin"] == "seed_document"
    assert metadata["content_type"] == "programming_document"
    assert metadata["language"] == "python"
    assert metadata["framework"] == "none"
    assert metadata["session_id"] == "global"
    assert metadata["chunk_index"] == 0

def test_ingest_pdf_extracts_and_ingests_text(
    tmp_path,
) -> None:
    """PDF text should be extracted and passed to the ingestion pipeline."""

    settings = Mock()
    settings.chunk_size = 100
    settings.chunk_overlap = 20

    chroma_manager = Mock()
    embeddings_service = Mock()
    pdf_service = Mock()

    embeddings_service.embed_documents.return_value = [
        [0.1, 0.2],
    ]

    pdf_service.extract_text.return_value = (
        "Python programming example."
    )

    service = RagIngestService(
        settings=settings,
        chroma_manager=chroma_manager,
        embeddings_service=embeddings_service,
        pdf_service=pdf_service,
    )

    pdf_path = tmp_path / "python_guide.pdf"
    pdf_path.write_bytes(b"fake pdf")

    result = service.ingest_pdf(
        pdf_path,
        language="python",
        framework="none",
    )

    assert result == 1

    pdf_service.extract_text.assert_called_once_with(
        pdf_path
    )

    embeddings_service.embed_documents.assert_called_once_with(
        ["Python programming example."]
    )

    chroma_manager.add_documents.assert_called_once()


def test_ingest_pdf_propagates_extraction_error(
    tmp_path,
) -> None:
    """PDF extraction failures should not be silently ignored."""

    settings = Mock()
    settings.chunk_size = 100
    settings.chunk_overlap = 20

    chroma_manager = Mock()
    embeddings_service = Mock()
    pdf_service = Mock()

    pdf_service.extract_text.side_effect = ValueError(
        "No readable text could be extracted from the PDF."
    )

    service = RagIngestService(
        settings=settings,
        chroma_manager=chroma_manager,
        embeddings_service=embeddings_service,
        pdf_service=pdf_service,
    )

    pdf_path = tmp_path / "empty.pdf"
    pdf_path.write_bytes(b"fake pdf")

    with pytest.raises(
        ValueError,
        match="No readable text could be extracted from the PDF.",
    ):
        service.ingest_pdf(pdf_path)

    embeddings_service.embed_documents.assert_not_called()
    chroma_manager.add_documents.assert_not_called()