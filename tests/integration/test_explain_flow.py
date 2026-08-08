"""Integration tests for the intent classification and routing flow."""

from unittest.mock import Mock

from langchain_core.messages import AIMessage

from src.models.schemas import Intent, IntentResult
from src.services.code_explainer import CodeExplainerService
from src.services.code_generator import CodeGeneratorService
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
        content="The function loops through the list and calculates the sum."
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
    assert response == (
        "The function loops through the list and calculates the sum."
    )

    classifier_llm.invoke_structured.assert_called_once()
    explainer_llm.invoke.assert_called_once()


def test_generate_request_flows_through_classifier_router_and_generator() -> None:
    """A GENERATE request reaches the code generator."""

    classifier_llm = Mock()
    classifier_llm.invoke_structured.return_value = IntentResult(
        intent=Intent.GENERATE
    )

    generator_llm = Mock()
    generator_llm.invoke.return_value = AIMessage(
        content=(
            "import requests\n\n"
            "def scrape(url):\n"
            "    return requests.get(url).text"
        )
    )

    explainer_llm = Mock()

    classifier = IntentClassifierService(
        llm_service=classifier_llm,
    )

    generator = CodeGeneratorService(
        llm_service=generator_llm,
    )

    explainer = CodeExplainerService(
        llm_service=explainer_llm,
    )

    router = AssistantRouter(
        code_explainer=explainer,
        code_generator=generator,
    )

    user_message = "Write a Python web scraper."

    intent = classifier.classify(user_message)

    response = router.route(
        intent=intent,
        user_message=user_message,
    )

    assert intent == Intent.GENERATE
    assert response == (
        "import requests\n\n"
        "def scrape(url):\n"
        "    return requests.get(url).text"
    )

    classifier_llm.invoke_structured.assert_called_once()
    generator_llm.invoke.assert_called_once()
    explainer_llm.invoke.assert_not_called()