"""Unit tests for conversation state management."""

from src.models.schemas import ConversationState
from src.services.conversation_state import ConversationStateService


def test_new_session_starts_in_normal_state() -> None:
    """A new session should start in NORMAL state."""

    service = ConversationStateService()

    assert service.get_state("session-1") == ConversationState.NORMAL


def test_state_can_be_changed() -> None:
    """A session state should be updateable."""

    service = ConversationStateService()

    service.set_state(
        "session-1",
        ConversationState.AWAITING_FEEDBACK,
    )

    assert (
        service.get_state("session-1")
        == ConversationState.AWAITING_FEEDBACK
    )


def test_state_is_tracked_per_session() -> None:
    """Different sessions should maintain independent states."""

    service = ConversationStateService()

    service.set_state(
        "session-1",
        ConversationState.AWAITING_FEEDBACK,
    )

    assert (
        service.get_state("session-1")
        == ConversationState.AWAITING_FEEDBACK
    )
    assert (
        service.get_state("session-2")
        == ConversationState.NORMAL
    )


def test_reset_returns_session_to_normal() -> None:
    """Resetting a session should return it to NORMAL."""

    service = ConversationStateService()

    service.set_state(
        "session-1",
        ConversationState.AWAITING_FEEDBACK,
    )

    service.reset_state("session-1")

    assert service.get_state("session-1") == ConversationState.NORMAL