import dataclasses
import uuid
from typing import Dict, List

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    SystemPromptPart,
    UserPromptPart,
    ToolReturnPart,
)


def _starts_turn(message: ModelMessage) -> bool:
    """True for a request that carries a new user prompt."""
    return (
        isinstance(message, ModelRequest)
        and any(isinstance(part, UserPromptPart) for part in message.parts)
        and not any(isinstance(part, ToolReturnPart) for part in message.parts)
    )


class InMemorySessionStore:
    """Simple in-memory session store for conversation history."""

    def __init__(self, max_messages_per_session: int = 20):
        if (
            isinstance(max_messages_per_session, bool)
            or not isinstance(max_messages_per_session, int)
            or max_messages_per_session < 1
        ):
            raise ValueError(
                "max_messages_per_session must be a positive integer, "
                f"got {max_messages_per_session!r}"
            )
        self._sessions: Dict[str, List[ModelMessage]] = {}
        self._max_messages = max_messages_per_session

    def create_session(self) -> str:
        """Create a new conversation session."""
        session_id = str(uuid.uuid4())
        self._sessions[session_id] = []
        return session_id

    def get_history(self, session_id: str) -> List[ModelMessage]:
        """Get conversation history for a session."""
        return list(self._sessions.get(session_id, []))

    def add_messages(self, session_id: str, messages: List[ModelMessage]) -> None:
        """Add messages to session history."""
        if session_id not in self._sessions:
            self._sessions[session_id] = []

        self._sessions[session_id].extend(messages)

        history = self._sessions[session_id]
        if len(history) > self._max_messages:
            self._sessions[session_id] = self._trim(history)

    def _trim(self, history: List[ModelMessage]) -> List[ModelMessage]:
        """Keep the most recent whole turns, plus the system prompt.

        A turn starts at a request with a user prompt, so a tool call is never
        separated from its result. If the latest turn alone is longer than the
        limit, it is kept whole. pydantic-ai only adds the system prompt when the
        history is empty, so it is copied onto the first kept request.
        """
        start = len(history) - self._max_messages
        boundaries = [i for i, m in enumerate(history) if _starts_turn(m)]
        later = [i for i in boundaries if i >= start]
        if later:
            cut = later[0]
        elif boundaries:
            cut = boundaries[-1]
        else:
            return history
        if cut == 0:
            return history

        kept = history[cut:]
        first = history[0]
        system_parts = (
            [p for p in first.parts if isinstance(p, SystemPromptPart)]
            if isinstance(first, ModelRequest)
            else []
        )
        if system_parts:
            kept[0] = dataclasses.replace(
                kept[0], parts=[*system_parts, *kept[0].parts]
            )
        return kept

    def clear_session(self, session_id: str) -> None:
        """Clear a session's history."""
        if session_id in self._sessions:
            del self._sessions[session_id]

    def list_sessions(self) -> List[str]:
        """List all active session IDs."""
        return list(self._sessions.keys())
