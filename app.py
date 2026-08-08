"""Streamlit user-interface entry point for the AI Coding Assistant."""

from __future__ import annotations

import streamlit as st

from src.config.settings import get_settings
from src.models.schemas import ChatMessage, ConversationState
from src.services.assistant_service import AssistantService
from src.utils.helpers import utc_timestamp


def initialise_session_state() -> None:
    """Create UI-session values without application business logic."""

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "conversation_state" not in st.session_state:
        st.session_state.conversation_state = ConversationState.NORMAL

    if "session_id" not in st.session_state:
        st.session_state.session_id = utc_timestamp()

    if "assistant_service" not in st.session_state:
        st.session_state.assistant_service = AssistantService()


def render_configuration_status() -> None:
    """Show user-facing configuration status in the sidebar."""

    settings = get_settings()

    with st.sidebar:
        st.header("Project status")
        st.caption("Milestone 5: LLM and explanation flow")

        if settings.groq_api_key:
            st.success("Groq API key configured")
        else:
            st.warning("GROQ_API_KEY is not configured.")


def render_messages() -> None:
    """Render the current conversation history."""

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def main() -> None:
    """Render and run the AI Coding Assistant."""

    st.set_page_config(
        page_title="AI Coding Assistant",
        page_icon="💻",
    )

    initialise_session_state()
    render_configuration_status()

    st.title("AI Coding Assistant")
    st.caption(
        "Ask programming questions or paste code to explain."
    )

    render_messages()

    prompt = st.chat_input(
        "Ask a programming question or paste code to explain"
    )

    if not prompt:
        return

    user_message = ChatMessage(
        role="user",
        content=prompt,
        session_id=st.session_state.session_id,
        created_at=utc_timestamp(),
    )

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt,
        }
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        assistant_service: AssistantService = (
            st.session_state.assistant_service
        )

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                assistant_message = (
                    assistant_service.process_message(
                        user_message
                    )
                )

            st.markdown(assistant_message.content)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": assistant_message.content,
            }
        )

    except Exception as exc:
        error_message = (
            f"Unable to process your request: {exc}"
        )

        with st.chat_message("assistant"):
            st.error(error_message)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": error_message,
            }
        )


if __name__ == "__main__":
    main()