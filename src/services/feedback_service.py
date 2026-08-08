"""Learn programming solutions supplied through user feedback."""

from __future__ import annotations

import re

from src.services.rag_ingest import RagIngestService


class FeedbackService:
    """Store user-provided programming solutions as reusable knowledge."""

    def __init__(
        self,
        rag_ingest_service: RagIngestService | None = None,
    ) -> None:
        """Initialize the feedback service."""

        self._rag_ingest_service = (
            rag_ingest_service or RagIngestService()
        )

    def is_solution(self, message: str) -> bool:
        """Determine whether a message looks like supplied source code."""

        normalized = message.strip()

        if not normalized:
            return False

        # Markdown code blocks are strong evidence that the user
        # supplied a programming solution.
        if re.search(
            r"```(?:python|rust|java|javascript|typescript|cpp|c\+\+|c#|go|"
            r"ruby|php|swift|kotlin|sql|bash|shell)?\s*\n",
            normalized,
            re.IGNORECASE,
        ):
            return True

        # Common source-code patterns.
        code_patterns = (
            r"^\s*(def|class|fn|struct|enum|impl|function)\s+\w+",
            r"^\s*(import|from)\s+[\w.]+",
            r"^\s*#include\s*[<\"]",
            r"^\s*(public|private|protected)\s+(class|static|void)",
            r"^\s*(let|const|var)\s+\w+\s*=",
        )

        return any(
            re.search(pattern, normalized, re.MULTILINE)
            for pattern in code_patterns
        )

    def learn_solution(
        self,
        solution: str,
        *,
        source: str = "user_feedback",
        language: str = "unknown",
        framework: str = "unknown",
    ) -> int:
        """Store a user-provided solution in the programming knowledge base."""

        if not solution.strip():
            raise ValueError("A non-empty solution is required.")

        return self._rag_ingest_service.ingest_text(
            solution,
            source=source,
            origin="user_feedback",
            content_type="programming_solution",
            language=language,
            framework=framework,
            session_id="global",
        )