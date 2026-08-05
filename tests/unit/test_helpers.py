"""Unit tests for shared helper functions."""

from __future__ import annotations

from src.utils.helpers import (
    create_chroma_metadata,
    extract_code_blocks,
    format_code_block,
)


def test_create_chroma_metadata_uses_the_complete_standard_schema() -> None:
    """Every metadata record contains the architecture-required fields."""
    metadata = create_chroma_metadata(
        source="unit-test",
        origin="seed_document",
        content_type="programming_document",
        language="python",
        framework="streamlit",
        session_id="session-1",
        chunk_index=2,
    )

    assert set(metadata) == {
        "source",
        "origin",
        "content_type",
        "language",
        "framework",
        "session_id",
        "created_at",
        "chunk_index",
    }
    assert metadata["chunk_index"] == 2
    assert metadata["session_id"] == "session-1"


def test_format_code_block_normalizes_python_code() -> None:
    """Code formatting produces one valid fenced Markdown block."""
    assert format_code_block(" print('hello') ") == "```python\nprint('hello')\n```"


def test_extract_code_blocks_returns_language_and_contents() -> None:
    """Code block extraction preserves all fenced blocks in input order."""
    markdown = "Before\n```python\nprint('hi')\n```\n```\nplain text\n```"

    assert extract_code_blocks(markdown) == [
        ("python", "print('hi')"),
        ("text", "plain text"),
    ]

