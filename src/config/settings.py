"""Centralized environment-backed application configuration."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationInfo, field_validator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


class Settings(BaseModel):
    """Validated settings shared by future application services."""

    groq_api_key: str | None = Field(default=None, repr=False)
    groq_model: str = "llama-3.3-70b-versatile"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    retrieval_top_k: int = 4
    chunk_size: int = 1000
    chunk_overlap: int = 200
    chroma_path: Path = PROJECT_ROOT / "data" / "chroma"
    knowledge_collection_name: str = "programming_knowledge"
    memory_collection_name: str = "conversation_memory"

    @field_validator("retrieval_top_k", "chunk_size")
    @classmethod
    def must_be_positive(cls, value: int) -> int:
        """Reject non-positive retrieval and chunking values."""
        if value <= 0:
            raise ValueError("Value must be greater than zero.")
        return value

    @field_validator("chunk_overlap")
    @classmethod
    def validate_chunk_overlap(cls, value: int, info: ValidationInfo) -> int:
        """Reject invalid overlap values after chunk-size validation."""
        if value < 0:
            raise ValueError("Chunk overlap cannot be negative.")
        chunk_size = info.data.get("chunk_size")
        if chunk_size is not None and value >= chunk_size:
            raise ValueError("Chunk overlap must be smaller than chunk size.")
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return one validated settings instance for the current process."""
    chroma_path = Path(os.getenv("CHROMA_PATH", "data/chroma"))
    if not chroma_path.is_absolute():
        chroma_path = PROJECT_ROOT / chroma_path

    return Settings.model_validate(
        {
            "groq_api_key": os.getenv("GROQ_API_KEY") or None,
            "groq_model": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            "embedding_model": os.getenv(
                "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            "retrieval_top_k": os.getenv("RETRIEVAL_TOP_K", "4"),
            "chunk_size": os.getenv("CHUNK_SIZE", "1000"),
            "chunk_overlap": os.getenv("CHUNK_OVERLAP", "200"),
            "chroma_path": chroma_path,
            "knowledge_collection_name": os.getenv(
                "KNOWLEDGE_COLLECTION_NAME", "programming_knowledge"
            ),
            "memory_collection_name": os.getenv(
                "MEMORY_COLLECTION_NAME", "conversation_memory"
            ),
        }
    )
