"""Extract executable source code from LLM-generated responses."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ExtractedCode:
    """Represent extracted source code and its detected language."""

    code: str
    language: str


class CodeExtractorService:
    """Extract source code and language from LLM-generated responses."""

    def extract(self, response: str) -> str:
        """Extract the first fenced code block or return raw response."""

        return self.extract_with_language(response).code

    def extract_with_language(
        self,
        response: str,
    ) -> ExtractedCode:
        """Extract source code together with its detected language."""

        if not response.strip():
            raise ValueError("LLM response cannot be empty.")

        match = re.search(
            r"```([a-zA-Z0-9_+#.-]+)?\s*\n?(.*?)```",
            response,
            re.DOTALL,
        )

        if match:
            raw_language = (
                match.group(1).strip().lower()
                if match.group(1)
                else "unknown"
            )

            code = match.group(2).strip()

            if code:
                language = self._detect_language(
                    code=code,
                    declared_language=raw_language,
                )

                return ExtractedCode(
                    code=code,
                    language=language,
                )

        code = response.strip()

        return ExtractedCode(
            code=code,
            language=self._detect_language(
                code=code,
                declared_language="unknown",
            ),
        )

    @staticmethod
    def _detect_language(
        *,
        code: str,
        declared_language: str,
    ) -> str:
        """Determine the most appropriate supported execution language."""

        normalized_language = (
            declared_language.strip().lower()
        )

        if normalized_language in {
            "python",
            "py",
            "python3",
        }:
            return "python"

        if normalized_language in {
            "bash",
            "sh",
            "shell",
            "zsh",
        }:
            if CodeExtractorService._looks_like_python(code):
                return "python"

            return normalized_language

        if normalized_language == "unknown":
            if CodeExtractorService._looks_like_python(code):
                return "python"

        return normalized_language

    @staticmethod
    def _looks_like_python(code: str) -> bool:
        """Detect common Python syntax in generated source code."""

        python_patterns = [
            r"^\s*def\s+\w+\s*\(",
            r"^\s*class\s+\w+.*:",
            r"^\s*from\s+\w+(?:\.\w+)*\s+import\s+",
            r"^\s*import\s+\w+",
            r"^\s*if\s+__name__\s*==\s*[\"']__main__[\"']\s*:",
            r"^\s*print\s*\(",
            r"^\s*raise\s+\w+Exception",
            r"^\s*for\s+\w+\s+in\s+",
            r"^\s*while\s+.+:",
            r"^\s*return\s+",
        ]

        return any(
            re.search(
                pattern,
                code,
                re.MULTILINE,
            )
            for pattern in python_patterns
        )