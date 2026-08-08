"""Manage the state of active assistant conversations."""

from __future__ import annotations

from src.models.schemas import ConversationState


class ConversationStateService:
    """Track the current state of each conversation session."""

    def __init__(self) -> None:
        """Initialize the conversation state store."""

        self._states: dict[str, ConversationState] = {}

    def get_state(self, session_id: str) -> ConversationState:
        """Return the current state for a session."""

        return self._states.get(
            session_id,
            ConversationState.NORMAL,
        )

    def set_state(
        self,
        session_id: str,
        state: ConversationState,
    ) -> None:
        """Set the current state for a session."""

        self._states[session_id] = state

    def reset_state(self, session_id: str) -> None:
        """Return a session to the normal conversation state."""

        self._states.pop(session_id, None)