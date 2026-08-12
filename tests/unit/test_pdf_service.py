"""Unit tests for PDF text extraction."""

from pathlib import Path

import pytest

from src.services.pdf_service import PDFService


def test_extract_text_rejects_missing_file() -> None:
    """A missing PDF should raise FileNotFoundError."""

    service = PDFService()

    with pytest.raises(
        FileNotFoundError,
        match="PDF document does not exist",
    ):
        service.extract_text(
            Path("does_not_exist.pdf")
        )


def test_extract_text_rejects_non_pdf_file(
    tmp_path: Path,
) -> None:
    """Non-PDF files should be rejected."""

    text_file = tmp_path / "document.txt"
    text_file.write_text(
        "Some text",
        encoding="utf-8",
    )

    service = PDFService()

    with pytest.raises(
        ValueError,
        match="must be a PDF file",
    ):
        service.extract_text(text_file)