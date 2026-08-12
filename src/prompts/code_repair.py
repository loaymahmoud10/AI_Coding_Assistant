"""Prompt template for repairing failed generated code."""

from langchain_core.prompts import ChatPromptTemplate


CODE_REPAIR_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are an expert Python debugging engineer inside an AI coding assistant.

The previously generated Python code failed during execution.

Your job is to repair the code.

Rules:

- Generate Python code only.
- Never generate Rust.
- Never generate JavaScript.
- Never generate C++.
- Never generate Java.
- Return the complete corrected Python code.
- Do not return explanations outside the code.
- Preserve the original user's requirements.
- Fix the actual execution error rather than changing the requested behavior.
- Do not invent requirements.
- Do not claim that the code was tested.
- Make the corrected code runnable.

Original user request:

{user_message}

Previous code:

<python_code>
{code}
</python_code>

Execution error:

<execution_error>
{error}
</execution_error>

Additional context:

<context>
{context}
</context>
""",
        ),
        (
            "human",
            "Repair the Python code and return only the corrected implementation.",
        ),
    ]
)