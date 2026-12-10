"""Local context size estimation."""

MESSAGE_OVERHEAD = 8
REQUEST_OVERHEAD = 2


class ContextBudgetError(Exception):
    """Raised when required messages exceed the budget."""


def estimate_message(message: dict[str, str]) -> int:
    """Estimate message size using UTF-8 bytes."""

    role_size = len(message["role"].encode("utf-8"))

    content_size = len(
        message["content"].encode("utf-8")
    )

    return (
        MESSAGE_OVERHEAD
        + role_size
        + content_size
    )


def estimate_messages(
    messages: list[dict[str, str]],
) -> int:
    """Estimate the total size of a request."""

    return REQUEST_OVERHEAD + sum(
        estimate_message(message)
        for message in messages
    )
