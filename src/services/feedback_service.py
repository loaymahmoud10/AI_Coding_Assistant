"""Learn programming solutions supplied through user feedback."""

from __future__ import annotations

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