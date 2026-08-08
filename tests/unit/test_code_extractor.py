"""Unit tests for the code extraction service."""

import pytest

from src.services.code_extractor import CodeExtractorService


def test_extracts_python_code_block() -> None:
    """Extract Python code from a fenced Markdown block."""

    service = CodeExtractorService()

    response = (
        "Here is the solution:\n\n"
        "```python\n"
        'print("Hello")\n'
        "```\n\n"
        "This prints a greeting."
    )

    result = service.extract(response)

    assert result == 'print("Hello")'


def test_extracts_code_block_without_language() -> None:
    """Extract code from a fenced block without a language marker."""

    service = CodeExtractorService()

    response = (
        "```\n"
        'print("Hello")\n'
        "```"
    )

    result = service.extract(response)

    assert result == 'print("Hello")'


def test_returns_raw_code_when_no_code_block_exists() -> None:
    """Return raw source code when the response is not Markdown."""

    service = CodeExtractorService()

    response = 'print("Hello")'

    result = service.extract(response)

    assert result == response


def test_extracts_multiline_code() -> None:
    """Preserve multiline source code inside a fenced block."""

    service = CodeExtractorService()

    response = (
        "**Merge Sort**\n\n"
        "```python\n"
        "def merge_sort(arr):\n"
        "    if len(arr) <= 1:\n"
        "        return arr\n"
        "\n"
        "    mid = len(arr) // 2\n"
        "    return merge_sort(arr[:mid])\n"
        "```"
    )

    result = service.extract(response)

    assert "def merge_sort(arr):" in result
    assert "if len(arr) <= 1:" in result
    assert "return merge_sort(arr[:mid])" in result


def test_rejects_empty_response() -> None:
    """Reject an empty LLM response."""

    service = CodeExtractorService()

    with pytest.raises(
        ValueError,
        match="LLM response cannot be empty.",
    ):
        service.extract("   ")


def test_extracts_python_language() -> None:
    """Extract Python code together with its language."""

    service = CodeExtractorService()

    response = (
        "```python\n"
        'print("Hello")\n'
        "```"
    )

    result = service.extract_with_language(response)

    assert result.code == 'print("Hello")'
    assert result.language == "python"


def test_extracts_rust_language() -> None:
    """Extract Rust code together with its language."""

    service = CodeExtractorService()

    response = (
        "```rust\n"
        "fn main() {\n"
        '    println!("Hello");\n'
        "}\n"
        "```"
    )

    result = service.extract_with_language(response)

    assert result.code == (
        "fn main() {\n"
        '    println!("Hello");\n'
        "}"
    )
    assert result.language == "rust"