"""Pydantic models and enums shared across the application."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class ConversationState(str, Enum):
    """The allowed states for an active conversation."""

    NORMAL = "normal"
    AWAITING_FEEDBACK = "awaiting_feedback"


class Intent(str, Enum):
    """Supported user-request routes."""

    EXPLAIN = "explain"
    GENERATE = "generate"


class RelevanceDecision(str, Enum):
    """Allowed outcomes of retrieved-context evaluation."""

    RELEVANT = "relevant"
    NOT_RELEVANT = "not_relevant"


class ExecutionStatus(str, Enum):
    """Possible outcomes of generated-code execution."""

    SUCCESS = "success"
    RUNTIME_ERROR = "runtime_error"
    MISSING_DEPENDENCY = "missing_dependency"
    TIMEOUT = "timeout"


class RelevanceResult(BaseModel):
    """Validated result returned by the relevance evaluator."""

    decision: RelevanceDecision


class ChromaMetadata(BaseModel):
    """Standard metadata schema required for every Chroma document."""

    source: str
    origin: str
    content_type: str
    language: str
    framework: str
    session_id: str
    created_at: str
    chunk_index: int = Field(ge=0)
    role: str | None = None


class RetrievedDocument(BaseModel):
    """One programming-knowledge document returned by vector retrieval."""

    document_id: str
    content: str
    metadata: ChromaMetadata
    distance: float | None = None

class SourceReference(BaseModel):
    """Reference to a document used by the RAG pipeline."""

    source: str
    chunk_index: int
    distance: float | None = None

class RetrievalResult(BaseModel):
    """A normalized retrieval response for one user query."""

    query: str
    documents: list[RetrievedDocument] = Field(
        default_factory=list
    )


class ChatMessage(BaseModel):
    """A normalized user or assistant conversation turn."""

    role: str
    content: str
    session_id: str
    created_at: str
    sources: list[SourceReference] = Field(
        default_factory=list
    )


class ExecutionResult(BaseModel):
    """Structured result returned by the code execution service."""

    stdout: str
    stderr: str
    exit_code: int
    execution_time_seconds: float = Field(ge=0)
    status: ExecutionStatus = ExecutionStatus.SUCCESS


class GenerationResult(BaseModel):
    """Structured result returned by the generation pipeline."""

    response: str
    execution: ExecutionResult | None = None
    awaiting_feedback: bool = False
    sources: list[SourceReference] = Field(
        default_factory=list
    )
    repair_attempts: int = Field(
        default=0,
        ge=0,
    )

class MemoryRetrievalResult(BaseModel):
    """A normalized retrieval response for conversation memory."""

    query: str
    messages: list[ChatMessage] = Field(
        default_factory=list
    )


class IntentResult(BaseModel):
    """Validated result returned by the intent classifier."""

    intent: Intent


class AssistantResponse(BaseModel):
    """Normalized response returned by the assistant router."""

    content: str
    execution: ExecutionResult | None = None
    awaiting_feedback: bool = False
    sources: list[SourceReference] = Field(
        default_factory=list
    )
    repair_attempts: int = Field(
        default=0,
        ge=0,
    )