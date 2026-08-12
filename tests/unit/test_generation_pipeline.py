"""Unit tests for the Python-only RAG generation pipeline."""

from unittest.mock import Mock

import pytest

from src.models.schemas import (
    ChromaMetadata,
    ExecutionResult,
    ExecutionStatus,
    RelevanceDecision,
    RetrievedDocument,
    RetrievalResult,
)

from src.services.code_extractor import ExtractedCode
from src.services.generation_pipeline import GenerationPipelineService


def _retrieved_document(
    content: str,
) -> RetrievedDocument:
    """Create a minimal retrieved document for pipeline tests."""

    return RetrievedDocument(
        document_id="doc-1",
        content=content,
        metadata=ChromaMetadata(
            source="test",
            origin="knowledge_base",
            content_type="code",
            language="python",
            framework="none",
            session_id="global",
            created_at="2026-08-08T00:00:00Z",
            chunk_index=0,
        ),
    )


def test_relevant_context_reaches_code_generator() -> None:
    """Relevant retrieved knowledge should reach generation."""

    rag_retriever = Mock()

    rag_retriever.retrieve.return_value = RetrievalResult(
        query="Write a FastAPI endpoint.",
        documents=[
            _retrieved_document(
                "FastAPI endpoint example."
            )
        ],
    )

    relevance_evaluator = Mock()

    relevance_evaluator.evaluate.return_value = (
        RelevanceDecision.RELEVANT
    )

    code_generator = Mock()
    code_generator.generate.return_value = "generated code"

    code_extractor = Mock()

    code_extractor.extract_with_language.return_value = (
        ExtractedCode(
            code="generated code",
            language="python",
        )
    )

    code_executor = Mock()

    code_executor.execute.return_value = ExecutionResult(
        stdout="",
        stderr="",
        exit_code=0,
        execution_time_seconds=0.01,
    )

    service = GenerationPipelineService(
        rag_retriever=rag_retriever,
        relevance_evaluator=relevance_evaluator,
        code_generator=code_generator,
        code_extractor=code_extractor,
        code_executor=code_executor,
    )

    result = service.generate(
        "Write a FastAPI endpoint."
    )

    assert result.response == "generated code"
    assert result.awaiting_feedback is False

    rag_retriever.retrieve.assert_called_once_with(
        "Write a FastAPI endpoint."
    )

    relevance_evaluator.evaluate.assert_called_once_with(
        user_message="Write a FastAPI endpoint.",
        retrieved_context=(
            "[Source 1]\n"
            "File: test\n"
            "Chunk: 0\n"
            "Content:\n"
            "FastAPI endpoint example."
    ),
            
    )

    code_generator.generate.assert_called_once_with(
        user_message="Write a FastAPI endpoint.",
        context=(
            "[Source 1]\n"
            "File: test\n"
            "Chunk: 0\n"
            "Content:\n"
            "FastAPI endpoint example."
        ),
    )


def test_not_relevant_context_still_allows_generation() -> None:
    """Irrelevant knowledge should not prevent code generation."""

    rag_retriever = Mock()

    rag_retriever.retrieve.return_value = RetrievalResult(
        query="Create a Python application.",
        documents=[
            _retrieved_document(
                "Python file-system utilities."
            )
        ],
    )

    relevance_evaluator = Mock()

    relevance_evaluator.evaluate.return_value = (
        RelevanceDecision.NOT_RELEVANT
    )

    code_generator = Mock()
    code_generator.generate.return_value = "generated code"

    code_extractor = Mock()

    code_extractor.extract_with_language.return_value = (
        ExtractedCode(
            code="print('generated')",
            language="python",
        )
    )

    code_executor = Mock()

    code_executor.execute.return_value = ExecutionResult(
        stdout="generated\n",
        stderr="",
        exit_code=0,
        execution_time_seconds=0.01,
    )

    service = GenerationPipelineService(
        rag_retriever=rag_retriever,
        relevance_evaluator=relevance_evaluator,
        code_generator=code_generator,
        code_extractor=code_extractor,
        code_executor=code_executor,
    )

    result = service.generate(
        "Create a Python application."
    )

    assert result.response == "generated code"
    assert result.execution is not None
    assert result.awaiting_feedback is False

    code_generator.generate.assert_called_once_with(
        user_message="Create a Python application.",
        context="No relevant knowledge was found.",
    )


def test_empty_retrieval_still_allows_generation() -> None:
    """Missing knowledge should not prevent code generation."""

    rag_retriever = Mock()

    rag_retriever.retrieve.return_value = RetrievalResult(
        query="Create a Python application.",
        documents=[],
    )

    relevance_evaluator = Mock()
    code_generator = Mock()

    code_generator.generate.return_value = (
        "```python\n"
        "print('generated')\n"
        "```"
    )

    code_extractor = Mock()

    code_extractor.extract_with_language.return_value = (
        ExtractedCode(
            code="print('generated')",
            language="python",
        )
    )

    code_executor = Mock()

    code_executor.execute.return_value = ExecutionResult(
        stdout="generated\n",
        stderr="",
        exit_code=0,
        execution_time_seconds=0.01,
    )

    service = GenerationPipelineService(
        rag_retriever=rag_retriever,
        relevance_evaluator=relevance_evaluator,
        code_generator=code_generator,
        code_extractor=code_extractor,
        code_executor=code_executor,
    )

    result = service.generate(
        "Create a Python application."
    )

    assert result.execution is not None
    assert result.awaiting_feedback is False

    relevance_evaluator.evaluate.assert_not_called()

    code_generator.generate.assert_called_once_with(
        user_message="Create a Python application.",
        context="No relevant knowledge was found.",
    )


def test_empty_user_message_is_rejected() -> None:
    """The pipeline should reject an empty request."""

    rag_retriever = Mock()

    service = GenerationPipelineService(
        rag_retriever=rag_retriever,
    )

    with pytest.raises(
        ValueError,
        match="A non-empty user message is required.",
    ):
        service.generate("   ")

    rag_retriever.retrieve.assert_not_called()


def test_generation_extracts_code_before_execution() -> None:
    """Only executable Python code should reach the executor."""

    rag_retriever = Mock()

    rag_retriever.retrieve.return_value = RetrievalResult(
        query="Write a Python function.",
        documents=[
            _retrieved_document(
                "Python functions."
            )
        ],
    )

    relevance_evaluator = Mock()

    relevance_evaluator.evaluate.return_value = (
        RelevanceDecision.RELEVANT
    )

    code_generator = Mock()

    code_generator.generate.return_value = (
        "**Python solution**\n\n"
        "```python\n"
        'print("Hello from the assistant")\n'
        "```\n\n"
        "This prints a greeting."
    )

    code_executor = Mock()

    code_executor.execute.return_value = ExecutionResult(
        stdout="Hello from the assistant\n",
        stderr="",
        exit_code=0,
        execution_time_seconds=0.01,
    )

    code_extractor = Mock()

    code_extractor.extract_with_language.return_value = (
        ExtractedCode(
            code='print("Hello from the assistant")',
            language="python",
        )
    )

    service = GenerationPipelineService(
        rag_retriever=rag_retriever,
        relevance_evaluator=relevance_evaluator,
        code_generator=code_generator,
        code_executor=code_executor,
        code_extractor=code_extractor,
    )

    result = service.generate(
        "Write a Python function."
    )

    assert result.response == (
        "**Python solution**\n\n"
        "```python\n"
        'print("Hello from the assistant")\n'
        "```\n\n"
        "This prints a greeting."
    )

    assert result.execution is not None
    assert result.execution.stdout == (
        "Hello from the assistant\n"
    )

    code_extractor.extract_with_language.assert_called_once_with(
        code_generator.generate.return_value
    )

    code_executor.execute.assert_called_once_with(
        'print("Hello from the assistant")',
        language="python",
    )


def test_rust_request_is_rejected_before_rag() -> None:
    """Rust requests should be rejected before retrieval."""

    rag_retriever = Mock()
    relevance_evaluator = Mock()
    code_generator = Mock()
    code_executor = Mock()

    service = GenerationPipelineService(
        rag_retriever=rag_retriever,
        relevance_evaluator=relevance_evaluator,
        code_generator=code_generator,
        code_executor=code_executor,
    )

    result = service.generate(
        "Write a Rust implementation of a red-black tree."
    )

    assert result.response == (
        "This AI coding assistant currently supports "
        "Python only. The requested language "
        "(rust) is not supported."
    )

    assert result.execution is None
    assert result.awaiting_feedback is False

    rag_retriever.retrieve.assert_not_called()
    relevance_evaluator.evaluate.assert_not_called()
    code_generator.generate.assert_not_called()
    code_executor.execute.assert_not_called()


def test_javascript_request_is_rejected_before_rag() -> None:
    """JavaScript requests should be rejected before retrieval."""

    rag_retriever = Mock()
    relevance_evaluator = Mock()
    code_generator = Mock()
    code_executor = Mock()

    service = GenerationPipelineService(
        rag_retriever=rag_retriever,
        relevance_evaluator=relevance_evaluator,
        code_generator=code_generator,
        code_executor=code_executor,
    )

    result = service.generate(
        "Write a JavaScript function that sorts an array."
    )

    assert result.response == (
        "This AI coding assistant currently supports "
        "Python only. The requested language "
        "(javascript) is not supported."
    )

    assert result.execution is None
    assert result.awaiting_feedback is False

    rag_retriever.retrieve.assert_not_called()
    relevance_evaluator.evaluate.assert_not_called()
    code_generator.generate.assert_not_called()
    code_executor.execute.assert_not_called()


def test_non_python_generated_code_is_not_executed() -> None:
    """Generated non-Python code should never reach the executor."""

    rag_retriever = Mock()

    rag_retriever.retrieve.return_value = RetrievalResult(
        query="Write a Python sorting function.",
        documents=[
            _retrieved_document(
                "Python sorting examples."
            )
        ],
    )

    relevance_evaluator = Mock()

    relevance_evaluator.evaluate.return_value = (
        RelevanceDecision.RELEVANT
    )

    code_generator = Mock()

    code_generator.generate.return_value = (
        "```rust\n"
        'fn main() { println!("Hello"); }\n'
        "```"
    )

    code_extractor = Mock()

    code_extractor.extract_with_language.return_value = (
        ExtractedCode(
            code='fn main() { println!("Hello"); }',
            language="rust",
        )
    )

    code_executor = Mock()

    service = GenerationPipelineService(
        rag_retriever=rag_retriever,
        relevance_evaluator=relevance_evaluator,
        code_generator=code_generator,
        code_extractor=code_extractor,
        code_executor=code_executor,
    )

    result = service.generate(
        "Write a Python sorting function."
    )

    assert result.execution is None
    assert result.awaiting_feedback is False

    assert "Python only" in result.response
    assert "rust" in result.response

    code_executor.execute.assert_not_called()


def test_generation_repairs_runtime_failure() -> None:
    """A runtime failure should trigger automatic code repair."""

    rag_retriever = Mock()

    rag_retriever.retrieve.return_value = RetrievalResult(
        query="Write a Python function.",
        documents=[
            _retrieved_document("Python function example.")
        ],
    )

    relevance_evaluator = Mock()
    relevance_evaluator.evaluate.return_value = (
        RelevanceDecision.RELEVANT
    )

    code_generator = Mock()
    code_generator.generate.return_value = (
        "```python\n"
        "print(undefined)\n"
        "```"
    )

    code_extractor = Mock()
    code_extractor.extract_with_language.side_effect = [
        ExtractedCode(
            code="print(undefined)",
            language="python",
        ),
        ExtractedCode(
            code="print('fixed')",
            language="python",
        ),
    ]

    code_executor = Mock()
    code_executor.execute.side_effect = [
        ExecutionResult(
            stdout="",
            stderr="NameError: name 'undefined' is not defined",
            exit_code=1,
            execution_time_seconds=0.01,
            status=ExecutionStatus.RUNTIME_ERROR,
        ),
        ExecutionResult(
            stdout="fixed\n",
            stderr="",
            exit_code=0,
            execution_time_seconds=0.01,
            status=ExecutionStatus.SUCCESS,
        ),
    ]

    code_repair = Mock()
    code_repair.repair.return_value = (
        "```python\n"
        "print('fixed')\n"
        "```"
    )

    service = GenerationPipelineService(
        rag_retriever=rag_retriever,
        relevance_evaluator=relevance_evaluator,
        code_generator=code_generator,
        code_executor=code_executor,
        code_extractor=code_extractor,
        code_repair=code_repair,
        max_repair_attempts=2,
    )

    result = service.generate(
        "Write a Python function."
    )

    assert result.execution is not None
    assert result.execution.status == ExecutionStatus.SUCCESS
    assert result.execution.stdout == "fixed\n"
    assert result.repair_attempts == 1


    code_repair.repair.assert_called_once_with(
        user_message="Write a Python function.",
        code="print(undefined)",
        error="NameError: name 'undefined' is not defined",
        context=(
            "[Source 1]\n"
            "File: test\n"
            "Chunk: 0\n"
            "Content:\n"
            "Python function example."
        ),
    )

    assert code_executor.execute.call_count == 2


def test_generation_stops_after_max_repair_attempts() -> None:
    """The pipeline should stop after the configured repair limit."""

    rag_retriever = Mock()

    rag_retriever.retrieve.return_value = RetrievalResult(
        query="Write Python code.",
        documents=[
            _retrieved_document("Python example.")
        ],
    )

    relevance_evaluator = Mock()
    relevance_evaluator.evaluate.return_value = (
        RelevanceDecision.RELEVANT
    )

    code_generator = Mock()
    code_generator.generate.return_value = (
        "```python\n"
        "print(broken)\n"
        "```"
    )

    code_extractor = Mock()
    code_extractor.extract_with_language.return_value = (
        ExtractedCode(
            code="print(broken)",
            language="python",
        )
    )

    code_executor = Mock()
    code_executor.execute.return_value = ExecutionResult(
        stdout="",
        stderr="NameError: broken",
        exit_code=1,
        execution_time_seconds=0.01,
        status=ExecutionStatus.RUNTIME_ERROR,
    )

    code_repair = Mock()
    code_repair.repair.return_value = (
        "```python\n"
        "print(broken)\n"
        "```"
    )

    service = GenerationPipelineService(
        rag_retriever=rag_retriever,
        relevance_evaluator=relevance_evaluator,
        code_generator=code_generator,
        code_executor=code_executor,
        code_extractor=code_extractor,
        code_repair=code_repair,
        max_repair_attempts=2,
    )

    result = service.generate(
        "Write Python code."
    )

    assert result.execution is not None
    assert result.execution.status == ExecutionStatus.RUNTIME_ERROR
    assert result.repair_attempts == 2


    assert code_repair.repair.call_count == 2
    assert code_executor.execute.call_count == 3