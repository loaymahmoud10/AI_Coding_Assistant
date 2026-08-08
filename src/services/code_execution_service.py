"""Execute generated Python source code through a controlled subprocess."""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from src.models.schemas import ExecutionResult, ExecutionStatus


class CodeExecutionService:
    """Execute Python source code and capture its execution result."""

    def __init__(
        self,
        timeout_seconds: int = 5,
        max_output_bytes: int = 64 * 1024,
    ) -> None:
        """Initialize the code execution service."""

        if timeout_seconds <= 0:
            raise ValueError("Timeout must be greater than zero.")

        if max_output_bytes <= 0:
            raise ValueError(
                "Maximum output size must be greater than zero."
            )

        self._timeout_seconds = timeout_seconds
        self._max_output_bytes = max_output_bytes

    def execute(
        self,
        code: str,
        *,
        language: str = "python",
    ) -> ExecutionResult:
        """Execute Python source code."""

        if not code.strip():
            raise ValueError("Code cannot be empty.")

        normalized_language = language.strip().lower()

        if normalized_language not in {"python", "py"}:
            raise ValueError(
                f"Unsupported execution language: {language}"
            )

        return self._execute_python(code)

    def _execute_python(
        self,
        code: str,
    ) -> ExecutionResult:
        """Execute Python source code."""

        start_time = time.perf_counter()

        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "generated_code.py"

            file_path.write_text(
                code,
                encoding="utf-8",
            )

            try:
                completed = subprocess.run(
                    [
                        sys.executable,
                        str(file_path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=self._timeout_seconds,
                    check=False,
                )

                execution_time = (
                    time.perf_counter() - start_time
                )

                stdout = self._limit_output(
                    completed.stdout
                )

                stderr = self._format_execution_error(
                    completed.stderr
                )

                stderr = self._limit_output(stderr)

                status = self._determine_status(
                    exit_code=completed.returncode,
                    stderr=stderr,
                )

                return ExecutionResult(
                    stdout=stdout,
                    stderr=stderr,
                    exit_code=completed.returncode,
                    execution_time_seconds=execution_time,
                    status=status,
                )

            except subprocess.TimeoutExpired as exc:
                return self._timeout_result(
                    start_time=start_time,
                    stdout=exc.stdout,
                    stderr=exc.stderr,
                )

    @staticmethod
    def _determine_status(
        *,
        exit_code: int,
        stderr: str,
    ) -> ExecutionStatus:
        """Determine the execution status."""

        if exit_code == 0:
            return ExecutionStatus.SUCCESS

        if "ModuleNotFoundError: No module named" in stderr:
            return ExecutionStatus.MISSING_DEPENDENCY

        return ExecutionStatus.RUNTIME_ERROR

    @staticmethod
    def _format_execution_error(
        stderr: str,
    ) -> str:
        """Make missing-dependency errors easier to understand."""

        if not stderr:
            return ""

        match = re.search(
            r"ModuleNotFoundError: No module named ['\"]([^'\"]+)['\"]",
            stderr,
        )

        if not match:
            return stderr

        module_name = match.group(1)

        return (
            f"Execution failed because the required Python "
            f"dependency '{module_name}' is not installed "
            f"in the execution environment.\n\n"
            f"Original error:\n"
            f"{stderr}"
        )

    def _timeout_result(
        self,
        *,
        start_time: float,
        stdout: str | bytes | None,
        stderr: str | bytes | None,
    ) -> ExecutionResult:
        """Create a standardized timeout execution result."""

        execution_time = (
            time.perf_counter() - start_time
        )

        normalized_stdout = self._limit_output(
            self._decode_output(stdout)
        )

        normalized_stderr = self._limit_output(
            self._decode_output(stderr)
        )

        timeout_message = (
            f"Execution timed out after "
            f"{self._timeout_seconds} seconds."
        )

        if normalized_stderr:
            normalized_stderr = (
                f"{normalized_stderr}\n{timeout_message}"
            )
        else:
            normalized_stderr = timeout_message

        return ExecutionResult(
            stdout=normalized_stdout,
            stderr=normalized_stderr,
            exit_code=-1,
            execution_time_seconds=execution_time,
            status=ExecutionStatus.TIMEOUT,
        )

    def _limit_output(
        self,
        output: str,
    ) -> str:
        """Limit captured output to the configured maximum size."""

        output_bytes = output.encode(
            "utf-8",
            errors="replace",
        )

        if len(output_bytes) <= self._max_output_bytes:
            return output

        truncated_bytes = output_bytes[
            : self._max_output_bytes
        ]

        truncated_output = truncated_bytes.decode(
            "utf-8",
            errors="replace",
        )

        return (
            f"{truncated_output}\n\n"
            f"[Output truncated after "
            f"{self._max_output_bytes} bytes.]"
        )

    @staticmethod
    def _decode_output(
        output: str | bytes | None,
    ) -> str:
        """Normalize subprocess output to a string."""

        if output is None:
            return ""

        if isinstance(output, bytes):
            return output.decode(
                "utf-8",
                errors="replace",
            )

        return output