"""Unit tests for the code repair prompt."""

from src.prompts.code_repair import CODE_REPAIR_PROMPT


def test_code_repair_prompt_requires_python() -> None:
    """The repair prompt should explicitly restrict generation to Python."""

    messages = CODE_REPAIR_PROMPT.format_messages(
        user_message="Write a binary search function.",
        code="def search(items, target):\n    return -1",
        error="NameError: name 'x' is not defined",
        context="Use standard Python.",
    )

    prompt_text = "\n".join(
        message.content
        for message in messages
    )

    assert "Generate Python code only." in prompt_text
    assert "Never generate Rust." in prompt_text
    assert "Never generate JavaScript." in prompt_text
    assert "Never generate C++." in prompt_text
    assert "Never generate Java." in prompt_text


def test_code_repair_prompt_includes_failure_context() -> None:
    """The repair prompt should include the debugging information."""

    messages = CODE_REPAIR_PROMPT.format_messages(
        user_message="Write a FastAPI endpoint.",
        code="from fastapi import FastAPI",
        error="ModuleNotFoundError: No module named 'fastapi'",
        context="The application currently supports Python only.",
    )

    prompt_text = "\n".join(
        message.content
        for message in messages
    )

    assert "Write a FastAPI endpoint." in prompt_text
    assert "from fastapi import FastAPI" in prompt_text
    assert "ModuleNotFoundError: No module named 'fastapi'" in prompt_text
    assert "The application currently supports Python only." in prompt_text


def test_code_repair_prompt_requires_complete_corrected_code() -> None:
    """The repair prompt should request a complete corrected implementation."""

    messages = CODE_REPAIR_PROMPT.format_messages(
        user_message="Fix this function.",
        code="def broken():\n    return undefined_variable",
        error="NameError: name 'undefined_variable' is not defined",
        context="",
    )

    prompt_text = "\n".join(
        message.content
        for message in messages
    )

    assert "Return the complete corrected Python code." in prompt_text
    assert "Fix the actual execution error" in prompt_text
    assert "return only the corrected implementation" in prompt_text