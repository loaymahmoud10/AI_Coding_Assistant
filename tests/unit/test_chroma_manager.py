"""Unit tests for the Chroma manager boundary."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.config.settings import Settings
from src.storage.chroma_manager import ChromaManager


class FakeCollection:
    """Minimal collection fake for manager unit tests."""

    def __init__(self) -> None:
        self.add_arguments: dict[str, Any] | None = None
        self.query_arguments: dict[str, Any] | None = None

    def add(self, **kwargs: Any) -> None:
        """Capture an add request."""
        self.add_arguments = kwargs

    def query(self, **kwargs: Any) -> dict[str, list[list[str]]]:
        """Capture a query request and return a Chroma-shaped result."""
        self.query_arguments = kwargs
        return {"documents": [["matching document"]]}


class FakeClient:
    """Minimal persistent-client fake for collection creation tests."""

    def __init__(self) -> None:
        self.collections: dict[str, FakeCollection] = {}
        self.is_closed = False

    def get_or_create_collection(
        self,
        name: str,
        **_: Any,
    ) -> FakeCollection:
        """Return one stable fake collection per collection name."""
        return self.collections.setdefault(name, FakeCollection())

    def close(self) -> None:
        """Record client cleanup."""
        self.is_closed = True


def test_manager_creates_and_caches_named_collections(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The manager must be the sole creator and cache owner of collections."""
    fake_client = FakeClient()
    monkeypatch.setattr(
        "src.storage.chroma_manager.chromadb.PersistentClient",
        lambda path: fake_client,
    )
    settings = Settings(chroma_path=tmp_path)
    manager = ChromaManager(settings)

    knowledge = manager.get_knowledge_collection()
    memory = manager.get_memory_collection()

    assert knowledge is manager.get_knowledge_collection()
    assert memory is manager.get_memory_collection()
    assert set(fake_client.collections) == {
        settings.knowledge_collection_name,
        settings.memory_collection_name,
    }


def test_add_documents_validates_lengths_before_calling_collection(
    tmp_path: Path,
) -> None:
    """Mismatched Chroma records should fail before any persistence call."""
    manager = ChromaManager(Settings(chroma_path=tmp_path))
    collection = FakeCollection()

    with pytest.raises(ValueError, match="equal lengths"):
        manager.add_documents(
            collection=collection,  # type: ignore[arg-type]
            ids=["one"],
            documents=["one", "two"],
            embeddings=[[0.1], [0.2]],
            metadatas=[{"source": "test"}, {"source": "test"}],
        )

    assert collection.add_arguments is None


def test_query_documents_passes_external_embedding_and_top_k(
    tmp_path: Path,
) -> None:
    """The manager must pass the caller-provided vector into Chroma unchanged."""
    manager = ChromaManager(Settings(chroma_path=tmp_path))
    collection = FakeCollection()

    result = manager.query_documents(
        collection=collection,  # type: ignore[arg-type]
        query_embedding=[0.1, 0.2],
        top_k=3,
    )

    assert result == {"documents": [["matching document"]]}
    assert collection.query_arguments == {
        "query_embeddings": [[0.1, 0.2]],
        "n_results": 3,
        "include": ["documents", "metadatas", "distances"],
    }


def test_query_documents_passes_metadata_filter(
    tmp_path: Path,
) -> None:
    """The manager must pass an optional metadata filter into Chroma."""
    manager = ChromaManager(Settings(chroma_path=tmp_path))
    collection = FakeCollection()

    manager.query_documents(
        collection=collection,  # type: ignore[arg-type]
        query_embedding=[0.1, 0.2],
        top_k=3,
        where={"session_id": "session-123"},
    )

    assert collection.query_arguments == {
        "query_embeddings": [[0.1, 0.2]],
        "n_results": 3,
        "include": ["documents", "metadatas", "distances"],
        "where": {"session_id": "session-123"},
    }


def test_query_documents_omits_metadata_filter_when_not_provided(
    tmp_path: Path,
) -> None:
    """The manager must not add a filter when none is requested."""
    manager = ChromaManager(Settings(chroma_path=tmp_path))
    collection = FakeCollection()

    manager.query_documents(
        collection=collection,  # type: ignore[arg-type]
        query_embedding=[0.1, 0.2],
        top_k=3,
    )

    assert collection.query_arguments == {
        "query_embeddings": [[0.1, 0.2]],
        "n_results": 3,
        "include": ["documents", "metadatas", "distances"],
    }


def test_close_releases_the_chroma_client(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Closing a manager must release the persistent client's resources."""
    fake_client = FakeClient()
    monkeypatch.setattr(
        "src.storage.chroma_manager.chromadb.PersistentClient",
        lambda path: fake_client,
    )
    manager = ChromaManager(Settings(chroma_path=tmp_path))
    manager.get_knowledge_collection()

    manager.close()

    assert fake_client.is_closed