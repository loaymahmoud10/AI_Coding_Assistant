"""Unit tests for the code execution service."""

import time

import pytest

from src.models.schemas import ExecutionStatus
from src.services.code_execution_service import CodeExecutionService


def test_execute_captures_stdout() -> None:
    """Successful code execution should capture stdout."""

    service = CodeExecutionService()

    result = service.execute(
        'print("Hello, world!")'
    )

    assert result.stdout.strip() == "Hello, world!"
    assert result.stderr == ""
    assert result.exit_code == 0
    assert result.status == ExecutionStatus.SUCCESS
    assert result.execution_time_seconds >= 0


def test_execute_captures_stderr_and_exit_code() -> None:
    """Failed code should return stderr and a non-zero exit code."""

    service = CodeExecutionService()

    result = service.execute(
        'raise ValueError("Something went wrong")'
    )

    assert result.stdout == ""
    assert "ValueError" in result.stderr
    assert "Something went wrong" in result.stderr
    assert result.exit_code != 0
    assert result.status == ExecutionStatus.RUNTIME_ERROR
    assert result.execution_time_seconds >= 0


def test_execute_runs_generated_python_code() -> None:
    """The service should execute actual generated Python code."""

    service = CodeExecutionService()

    code = """
numbers = [1, 2, 3, 4, 5]
total = sum(numbers)
print(total)
"""

    result = service.execute(code)

    assert result.stdout.strip() == "15"
    assert result.exit_code == 0
    assert result.status == ExecutionStatus.SUCCESS


def test_execute_rejects_empty_code() -> None:
    """Empty source code should be rejected."""

    service = CodeExecutionService()

    with pytest.raises(
        ValueError,
        match="Code cannot be empty.",
    ):
        service.execute("   ")


def test_execute_times_out() -> None:
    """Long-running code should be stopped after the configured timeout."""

    service = CodeExecutionService(timeout_seconds=1)

    start = time.perf_counter()

    result = service.execute(
        """
while True:
    pass
"""
    )

    elapsed = time.perf_counter() - start

    assert result.exit_code == -1
    assert "timed out" in result.stderr.lower()
    assert result.status == ExecutionStatus.TIMEOUT
    assert elapsed < 3


def test_execute_rejects_unsupported_language() -> None:
    """Unsupported programming languages should be rejected."""

    service = CodeExecutionService()

    with pytest.raises(
        ValueError,
        match="Unsupported execution language: javascript",
    ):
        service.execute(
            "print('hello')",
            language="javascript",
        )


def test_rejects_invalid_output_limit() -> None:
    """An invalid output limit should be rejected."""

    with pytest.raises(
        ValueError,
        match="Maximum output size must be greater than zero.",
    ):
        CodeExecutionService(max_output_bytes=0)


def test_output_limit_can_be_configured() -> None:
    """The executor should accept a custom output limit."""

    service = CodeExecutionService(
        max_output_bytes=1024,
    )

    assert service._max_output_bytes == 1024


def test_execute_reports_missing_python_dependency() -> None:
    """Missing Python dependencies should be clearly reported."""

    service = CodeExecutionService()

    result = service.execute(
        "from fastapi import FastAPI\n"
        "app = FastAPI()\n"
    )

    if result.exit_code == 0:
        pytest.skip(
            "FastAPI is installed in the current execution environment."
        )

    assert result.status == ExecutionStatus.MISSING_DEPENDENCY
    assert "dependency" in result.stderr.lower()
    assert "fastapi" in result.stderr.lower()
    assert "not installed" in result.stderr.lower()