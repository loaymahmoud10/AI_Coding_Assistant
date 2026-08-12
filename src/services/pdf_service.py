"""Extract text from PDF documents for RAG ingestion."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader


class PDFService:
    """Extract readable text from PDF documents."""

    def extract_text(self, file_path: Path) -> str:
        """Extract and combine text from all pages of a PDF."""

        if not file_path.is_file():
            raise FileNotFoundError(
                f"PDF document does not exist: {file_path}"
            )

        if file_path.suffix.lower() != ".pdf":
            raise ValueError(
                "The uploaded document must be a PDF file."
            )

        reader = PdfReader(str(file_path))

        pages: list[str] = []

        for page in reader.pages:
            text = page.extract_text()

            if text and text.strip():
                pages.append(text.strip())

        extracted_text = "\n\n".join(pages).strip()

        if not extracted_text:
            raise ValueError(
                "No readable text could be extracted from the PDF."
            )

        return extracted_text