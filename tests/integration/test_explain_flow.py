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