"""Streamlit user-interface entry point for the AI Coding Assistant."""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from src.storage.chroma_manager import ChromaManager
from src.config.settings import get_settings
from src.models.schemas import ChatMessage, ConversationState
from src.services.assistant_service import AssistantService
from src.services.rag_ingest import RagIngestService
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

    if "rag_ingest_service" not in st.session_state:
        st.session_state.rag_ingest_service = RagIngestService()


def render_configuration_status() -> None:
    """Show user-facing configuration status in the sidebar."""

    settings = get_settings()

    with st.sidebar:
        st.header("Project status")
        st.caption("AI Coding Assistant")

        if settings.groq_api_key:
            st.success("Groq API key configured")
        else:
            st.warning("GROQ_API_KEY is not configured.")


def render_knowledge_base() -> None:
    """Render the PDF knowledge-base uploader and ingestion controls."""

    with st.sidebar:
        st.divider()
        st.header("Knowledge Base")
        st.caption(
            "Upload programming documentation to add it to "
            "the RAG knowledge base."
        )

        uploaded_file = st.file_uploader(
            "Upload a programming PDF",
            type=["pdf"],
            help=(
                "Upload documentation, tutorials, "
                "or programming references."
            ),
        )

        if uploaded_file is not None:
            st.caption(
                f"Selected: {uploaded_file.name}"
            )

            if st.button(
                "Ingest PDF",
                use_container_width=True,
            ):
                try:
                    rag_ingest_service: RagIngestService = (
                        st.session_state.rag_ingest_service
                    )

                    with st.spinner("Processing PDF..."):
                        temporary_path = (
                            Path(tempfile.gettempdir())
                            / uploaded_file.name
                        )

                        temporary_path.write_bytes(
                            uploaded_file.getvalue()
                        )

                        try:
                            chunk_count = (
                                rag_ingest_service.ingest_pdf(
                                    temporary_path,
                                    session_id=(
                                        st.session_state.session_id
                                    ),
                                )
                            )
                        finally:
                            temporary_path.unlink(
                                missing_ok=True
                            )

                    st.success(
                        f"Successfully indexed {chunk_count} "
                        f"chunk{'s' if chunk_count != 1 else ''}."
                    )

                except Exception as exc:
                    st.error(
                        f"PDF ingestion failed: {exc}"
                    )

        st.divider()

        if st.button(
            "Reset Knowledge Base",
            use_container_width=True,
        ):
            try:
                chroma_manager = ChromaManager()

                chroma_manager.reset_knowledge_collection()

                st.success(
                    "Knowledge base reset successfully."
                )

            except Exception as exc:
                st.error(
                    f"Knowledge base reset failed: {exc}"
                )


def render_sources(sources: list) -> None:
    """Render RAG source references for an assistant response."""

    if not sources:
        return

    with st.expander("Sources"):
        for source in sources:
            st.markdown(
                f"**📄 {source.source}**  \n"
                f"Chunk: `{source.chunk_index}`"
            )


def render_messages() -> None:
    """Render the current conversation history."""

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            sources = message.get("sources", [])

            render_sources(sources)


def main() -> None:
    """Render and run the AI Coding Assistant."""

    st.set_page_config(
        page_title="AI Coding Assistant",
        page_icon="💻",
    )

    initialise_session_state()
    render_configuration_status()
    render_knowledge_base()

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

            st.markdown(
                assistant_message.content
            )

            render_sources(
                assistant_message.sources
            )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": assistant_message.content,
                "sources": assistant_message.sources,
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
                "sources": [],
            }
        )


if __name__ == "__main__":
    main()