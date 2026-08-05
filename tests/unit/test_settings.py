"""Unit tests for centralized configuration."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.config.settings import Settings, get_settings


def test_get_settings_reads_retrieval_configuration_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retrieval values must be configurable rather than service-local constants."""
    monkeypatch.setenv("RETRIEVAL_TOP_K", "6")
    monkeypatch.setenv("CHUNK_SIZE", "600")
    monkeypatch.setenv("CHUNK_OVERLAP", "100")
    get_settings.cache_clear()

    try:
        settings = get_settings()

        assert settings.retrieval_top_k == 6
        assert settings.chunk_size == 600
        assert settings.chunk_overlap == 100
    finally:
        get_settings.cache_clear()


def test_settings_rejects_chunk_overlap_equal_to_chunk_size() -> None:
    """Invalid retrieval configuration fails early and clearly."""
    with pytest.raises(ValidationError, match="Chunk overlap must be smaller"):
        Settings(chunk_size=100, chunk_overlap=100)


def test_get_settings_returns_pydantic_validation_error_for_invalid_environment_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid environment values must receive a structured settings error."""
    monkeypatch.setenv("RETRIEVAL_TOP_K", "not-a-number")
    get_settings.cache_clear()

    try:
        with pytest.raises(ValidationError, match="retrieval_top_k"):
            get_settings()
    finally:
        get_settings.cache_clear()
