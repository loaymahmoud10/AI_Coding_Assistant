"""Integration tests for the classifier, router, and generation flows."""

from unittest.mock import Mock

from langchain_core.messages import AIMessage

from src.models.schemas import (
    AssistantResponse,
    GenerationResult,
    Intent,
    IntentResult,
)
from src.services.code_explainer import CodeExplainerService
from src.services.intent_classifier import IntentClassifierService
from src.services.router import AssistantRouter

from src.models.schemas import (
    AssistantResponse,
    ChromaMetadata,
    ExecutionResult,
    GenerationResult,
    Intent,
    IntentResult,
    RelevanceDecision,
    RetrievedDocument,
    RetrievalResult,
)
from src.services.code_extractor import CodeExtractorService
from src.services.code_execution_service import CodeExecutionService
from src.services.generation_pipeline import GenerationPipelineService


def test_explain_request_flows_through_classifier_router_and_explainer() -> None:
    """An EXPLAIN request reaches the code explainer."""

    classifier_llm = Mock()
    classifier_llm.invoke_structured.return_value = IntentResult(
        intent=Intent.EXPLAIN
    )

    explainer_llm = Mock()
    explainer_llm.invoke.return_value = AIMessage(
        content=(
            "The function loops through the list and calculates the sum."
        )
    )

    classifier = IntentClassifierService(
        llm_service=classifier_llm,
    )

    explainer = CodeExplainerService(
        llm_service=explainer_llm,
    )

    router = AssistantRouter(
        code_explainer=explainer,
    )

    user_message = "Explain what this function does."

    intent = classifier.classify(user_message)

    response = router.route(
        intent=intent,
        user_message=user_message,
        context="def add_all(numbers): return sum(numbers)",
    )

    assert intent == Intent.EXPLAIN

    assert response == AssistantResponse(
        content=(
            "The function loops through the list and calculates the sum."
        ),
        awaiting_feedback=False,
    )

    classifier_llm.invoke_structured.assert_called_once()
    explainer_llm.invoke.assert_called_once()


def test_generate_request_flows_through_classifier_router_and_generator() -> None:
    """A GENERATE request reaches the generation pipeline."""

    classifier_llm = Mock()
    classifier_llm.invoke_structured.return_value = IntentResult(
        intent=Intent.GENERATE
    )

    generation_pipeline = Mock()
    generation_pipeline.generate.return_value = GenerationResult(
        response=(
            "import requests\n\n"
            "def scrape(url):\n"
            "    return requests.get(url).text"
        ),
        awaiting_feedback=False,
    )

    explainer_llm = Mock()

    classifier = IntentClassifierService(
        llm_service=classifier_llm,
    )

    explainer = CodeExplainerService(
        llm_service=explainer_llm,
    )

    router = AssistantRouter(
        code_explainer=explainer,
        generation_pipeline=generation_pipeline,
    )

    user_message = "Write a Python web scraper."

    intent = classifier.classify(user_message)

    response = router.route(
        intent=intent,
        user_message=user_message,
    )

    assert intent == Intent.GENERATE

    assert response == AssistantResponse(
        content=(
            "import requests\n\n"
            "def scrape(url):\n"
            "    return requests.get(url).text"
        ),
        awaiting_feedback=False,
    )

    classifier_llm.invoke_structured.assert_called_once()

    generation_pipeline.generate.assert_called_once_with(
        user_message=user_message,
    )

    explainer_llm.invoke.assert_not_called()


def test_generate_request_extracts_and_executes_python_code() -> None:
    """Generated Python Markdown should be extracted and executed."""

    classifier_llm = Mock()
    classifier_llm.invoke_structured.return_value = IntentResult(
        intent=Intent.GENERATE
    )

    rag_retriever = Mock()
    rag_retriever.retrieve.return_value = RetrievalResult(
        query="Write Python code that prints a greeting.",
        documents=[
            RetrievedDocument(
                document_id="doc-1",
                content="Python programming example.",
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
        'print("Hello from the AI Coding Assistant")\n'
        "```\n\n"
        "This prints a greeting."
    )

    generation_pipeline = GenerationPipelineService(
        rag_retriever=rag_retriever,
        relevance_evaluator=relevance_evaluator,
        code_generator=code_generator,
        code_extractor=CodeExtractorService(),
        code_executor=CodeExecutionService(),
    )

    classifier = IntentClassifierService(
        llm_service=classifier_llm,
    )

    router = AssistantRouter(
        generation_pipeline=generation_pipeline,
    )

    user_message = (
        'Write Python code that prints '
        '"Hello from the AI Coding Assistant".'
    )

    intent = classifier.classify(user_message)

    response = router.route(
        intent=intent,
        user_message=user_message,
    )

    assert intent == Intent.GENERATE

    assert response.content == (
        "**Python solution**\n\n"
        "```python\n"
        'print("Hello from the AI Coding Assistant")\n'
        "```\n\n"
        "This prints a greeting."
    )

    assert response.awaiting_feedback is False

    classifier_llm.invoke_structured.assert_called_once()

    rag_retriever.retrieve.assert_called_once_with(
        user_message
    )

    relevance_evaluator.evaluate.assert_called_once_with(
        user_message=user_message,
         retrieved_context=(
            "[Source 1]\n"
            "File: test\n"
            "Chunk: 0\n"
            "Content:\n"
            "Python programming example."
        ),
    )

    code_generator.generate.assert_called_once_with(
        user_message=user_message,
        context=(
            "[Source 1]\n"
            "File: test\n"
            "Chunk: 0\n"
            "Content:\n"
            "Python programming example."
        ),
    )