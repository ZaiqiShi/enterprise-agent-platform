"""Sliding-window conversation memory."""

from collections import deque


class ConversationMemory:
    """Store recent completed conversation turns."""

    def __init__(
        self,
        system_prompt: str,
        max_turns: int = 5,
    ) -> None:

        if max_turns <= 0:
            raise ValueError("max_turns must be positive.")

        self.system_prompt = system_prompt

        self._history: deque[tuple[str, str]] = deque(
            maxlen=max_turns
        )

    def add_turn(
        self,
        user_message: str,
        assistant_message: str,
    ) -> None:
        """Store a completed conversation turn."""

        self._history.append(
            (user_message, assistant_message)
        )

    def build_messages(
        self,
        user_message: str,
    ) -> list[dict[str, str]]:
        """Build messages for the next LLM request."""

        messages = [
            {
                "role": "system",
                "content": self.system_prompt,
            }
        ]

        for question, answer in self._history:

            messages.append({
                "role": "user",
                "content": question,
            })

            messages.append({
                "role": "assistant",
                "content": answer,
            })

        messages.append({
            "role": "user",
            "content": user_message,
        })

        return messages

    def clear(self) -> None:
        """Clear conversation history."""

        self._history.clear()

    def __len__(self) -> int:
        """Return the number of stored conversation turns."""

        return len(self._history)
