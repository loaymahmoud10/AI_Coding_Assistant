"""Unit tests for the assistant router."""

from unittest.mock import Mock

import pytest

from src.models.schemas import Intent
from src.services.router import AssistantRouter


def test_explain_routes_to_code_explainer() -> None:
    """EXPLAIN requests must be sent to the code explainer."""

    code_explainer = Mock()
    code_explainer.explain.return_value = "This code creates a list."

    router = AssistantRouter(code_explainer=code_explainer)

    result = router.route(
        intent=Intent.EXPLAIN,
        user_message="Explain this code.",
        context="numbers = [1, 2, 3]",
    )

    assert result == "This code creates a list."

    code_explainer.explain.assert_called_once_with(
        user_message="Explain this code.",
        context="numbers = [1, 2, 3]",
    )


def test_generate_is_not_implemented_yet() -> None:
    """GENERATION must remain outside Milestone 5."""

    code_explainer = Mock()
    router = AssistantRouter(code_explainer=code_explainer)

    with pytest.raises(
        NotImplementedError,
        match="Code generation is not available yet",
    ):
        router.route(
            intent=Intent.GENERATE,
            user_message="Write a Python API.",
        )

    code_explainer.explain.assert_not_called()


def test_router_propagates_explainer_response() -> None:
    """Return the exact response produced by the explanation service."""

    code_explainer = Mock()
    code_explainer.explain.return_value = (
        "The function iterates over the input list."
    )

    router = AssistantRouter(code_explainer=code_explainer)

    result = router.route(
        intent=Intent.EXPLAIN,
        user_message="Explain this function.",
    )

    assert result == "The function iterates over the input list."