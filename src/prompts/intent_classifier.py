"""Prompt template for classifying coding-assistant requests."""

from langchain_core.prompts import ChatPromptTemplate


INTENT_CLASSIFIER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are the intent classifier for an AI coding assistant.

Classify the user's request into exactly one of these intents:

- explain: The user wants existing code, an error, a concept,
  or a programming behavior explained.
- generate: The user wants code, a solution, an implementation,
  or a new program produced.

Return only the structured output requested by the application.
Do not solve the user's programming problem.
Do not provide explanations.

Examples:

User: "Explain what this Python function does."
Intent: explain

User: "Why am I getting this error?"
Intent: explain

User: "What does this code mean?"
Intent: explain

User: "Write a Python web scraper."
Intent: generate

User: "Create a REST API using FastAPI."
Intent: generate

User: "Implement binary search in C++."
Intent: generate
""",
        ),
        ("human", "{user_message}"),
    ]
)