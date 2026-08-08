"""Shared LangChain/Groq LLM boundary."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TypeVar

from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel

from src.config.settings import Settings, get_settings


StructuredOutput = TypeVar("StructuredOutput", bound=BaseModel)


class LLMService:
    """Provide the application's shared Groq/LangChain model."""

    def __init__(self, settings: Settings | None = None) -> None:
        """Initialize the LLM service without creating the model immediately."""

        self._settings = settings or get_settings()
        self._llm: ChatGroq | None = None

    def invoke(
        self,
        messages: list[BaseMessage],
    ) -> BaseMessage:
        """Send messages to Groq and return the complete response."""

        return self._get_llm().invoke(messages)

    def invoke_structured(
        self,
        messages: list[BaseMessage],
        schema: type[StructuredOutput],
    ) -> StructuredOutput:
        """Invoke Groq and validate the response against a Pydantic schema."""

        structured_llm = self._get_llm().with_structured_output(schema)
        return structured_llm.invoke(messages)

    def stream(
        self,
        messages: list[BaseMessage],
    ) -> Iterator[BaseMessage]:
        """Stream a Groq response message by message."""

        yield from self._get_llm().stream(messages)

    def _get_llm(self) -> ChatGroq:
        """Initialize and cache the configured Groq model."""

        if self._llm is None:
            if not self._settings.groq_api_key:
                raise ValueError(
                    "GROQ_API_KEY is required before using the LLM service."
                )

            self._llm = ChatGroq(
                api_key=self._settings.groq_api_key,
                model=self._settings.groq_model,
            )

        return self._llm