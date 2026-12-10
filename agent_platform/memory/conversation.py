"""Conversation memory with context budget control."""

from collections import deque

from agent_platform.memory.budget import (
    ContextBudgetError,
    estimate_messages,
    estimate_message,
)


class ConversationMemory:
    """Store and select recent conversation turns."""

    def __init__(
        self,
        system_prompt: str,
        max_turns: int = 5,
        max_input_units: int | None = None,
    ) -> None:

        if max_turns <= 0:
            raise ValueError(
                "max_turns must be positive."
            )

        if (
            max_input_units is not None
            and max_input_units <= 0
        ):
            raise ValueError(
                "max_input_units must be positive."
            )

        self.system_prompt = system_prompt
        self.max_input_units = max_input_units

        self._history: deque[tuple[str, str]] = deque(
            maxlen=max_turns
        )

    def add_turn(
        self,
        user_message: str,
        assistant_message: str,
    ) -> None:

        self._history.append(
            (user_message, assistant_message)
        )

    def build_messages(
        self,
        user_message: str,
    ) -> list[dict[str, str]]:

        system_message = {
            "role": "system",
            "content": self.system_prompt,
        }

        current_message = {
            "role": "user",
            "content": user_message,
        }

        required_messages = [
            system_message,
            current_message,
        ]

        used_units = estimate_messages(
            required_messages
        )

        budget = self.max_input_units

        if budget is not None and used_units > budget:
            raise ContextBudgetError(
                f"Required messages exceed input budget: "
                f"{used_units}/{budget} estimated units."
            )

        selected_turns = deque()

        for question, answer in reversed(self._history):

            user = {
                "role": "user",
                "content": question,
            }

            assistant = {
                "role": "assistant",
                "content": answer,
            }

            turn_units = (
                estimate_message(user)
                + estimate_message(assistant)
            )

            if (
                budget is not None
                and used_units + turn_units > budget
            ):
                break

            selected_turns.appendleft(
                (user, assistant)
            )

            used_units += turn_units

        messages = [system_message]

        for user, assistant in selected_turns:
            messages.extend([user, assistant])

        messages.append(current_message)

        return messages

    def clear(self) -> None:
        self._history.clear()

    def __len__(self) -> int:
        return len(self._history)
