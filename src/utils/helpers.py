"""Small reusable helpers with no UI, LLM, or database responsibilities."""

from __future__ import annotations

import re
from datetime import UTC, datetime

from src.models.schemas import ChromaMetadata


def utc_timestamp() -> str:
    """Return a timezone-aware UTC timestamp in ISO 8601 format."""
    return datetime.now(UTC).isoformat()


def create_chroma_metadata(
    *,
    source: str,
    origin: str,
    content_type: str,
    language: str = "unknown",
    framework: str = "unknown",
    session_id: str = "global",
    chunk_index: int = 0,
    role: str | None = None,
) -> dict[str, str | int]:
    """Create the standard metadata dictionary required for Chroma records."""
    metadata = ChromaMetadata(
        source=source,
        origin=origin,
        content_type=content_type,
        language=language,
        framework=framework,
        session_id=session_id,
        created_at=utc_timestamp(),
        chunk_index=chunk_index,
        role=role,
    )
    return metadata.model_dump(exclude_none=True)


def format_code_block(code: str, language: str = "python") -> str:
    """Return code in a normalized Markdown fenced block."""
    return f"```{language}\n{code.strip()}\n```"


def extract_code_blocks(markdown: str) -> list[tuple[str, str]]:
    """Extract ``(language, code)`` pairs from Markdown fenced code blocks."""
    pattern = re.compile(r"```(?P<language>[^\n`]*)\n(?P<code>.*?)```", re.DOTALL)
    return [
        (match.group("language").strip() or "text", match.group("code").strip())
        for match in pattern.finditer(markdown)
    ]

