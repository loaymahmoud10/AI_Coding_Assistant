"""Streamlit user-interface entry point for the AI Coding Assistant."""

from __future__ import annotations

import streamlit as st

from src.config.settings import get_settings
from src.models.schemas import ConversationState


def initialise_session_state() -> None:
    """Create UI-session values without performing application business logic."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "conversation_state" not in st.session_state:
        st.session_state.conversation_state = ConversationState.NORMAL


def render_configuration_status() -> None:
    """Show only user-facing configuration status in the Streamlit sidebar."""
    settings = get_settings()
    with st.sidebar:
        st.header("Project status")
        st.caption("Milestone 1: application shell")
        if settings.groq_api_key:
            st.success("Groq API key configured")
        else:
            st.info("Add GROQ_API_KEY to .env before LLM features are enabled.")


def main() -> None:
    """Render the Milestone 1 chat interface."""
    st.set_page_config(page_title="AI Coding Assistant", page_icon="💻")
    initialise_session_state()
    render_configuration_status()

    st.title("AI Coding Assistant")
    st.caption("Architecture complete — Milestone 1 foundation")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask a programming question or paste code to explain")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        notice = "Chat processing will be enabled in the next implementation milestone."
        st.session_state.messages.append({"role": "assistant", "content": notice})
        with st.chat_message("assistant"):
            st.markdown(notice)


if __name__ == "__main__":
    main()

