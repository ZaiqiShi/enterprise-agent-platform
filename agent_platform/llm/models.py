"""Data models for language model responses."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    reasoning_tokens: int | None = None
    cached_tokens: int | None = None

    @classmethod
    def from_api(cls, data: object) -> "TokenUsage":
        """Parse token usage returned by the model API."""

        if not isinstance(data, dict):
            return cls()

        def get_count(value: object) -> int | None:
            if type(value) is int and value >= 0:
                return value
            return None

        completion_details = data.get(
            "completion_tokens_details"
        )

        if not isinstance(completion_details, dict):
            completion_details = {}

        prompt_details = data.get(
            "prompt_tokens_details"
        )

        if not isinstance(prompt_details, dict):
            prompt_details = {}

        return cls(
            prompt_tokens=get_count(
                data.get("prompt_tokens")
            ),
            completion_tokens=get_count(
                data.get("completion_tokens")
            ),
            total_tokens=get_count(
                data.get("total_tokens")
            ),
            reasoning_tokens=get_count(
                completion_details.get("reasoning_tokens")
            ),
            cached_tokens=get_count(
                prompt_details.get("cached_tokens")
            ),
        )


@dataclass(frozen=True)
class ChatResult:
    content: str
    usage: TokenUsage
