"""Bounded retry policy for streaming LLM requests."""

import math
import random
import time

from collections.abc import Callable, Generator
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import TypeVar

from agent_platform.llm.client import LLMError


T = TypeVar("T")


class RetryableLLMError(LLMError):
    """A failure eligible for bounded retry."""

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        retry_after: float | None = None,
    ) -> None:

        super().__init__(message)

        self.reason = reason
        self.retry_after = retry_after


@dataclass(frozen=True)
class RetryPolicy:

    max_attempts: int = 3
    base_delay: float = 0.5
    max_delay: float = 8.0

    def __post_init__(self) -> None:

        if (
            type(self.max_attempts) is not int
            or not 1 <= self.max_attempts <= 10
        ):
            raise ValueError(
                "max_attempts must be between 1 and 10."
            )

        if not (
            math.isfinite(self.base_delay)
            and math.isfinite(self.max_delay)
            and 0 < self.base_delay <= self.max_delay
        ):
            raise ValueError("Invalid retry delays.")

    def delay_limit(self, attempt: int) -> float:

        return min(
            self.max_delay,
            self.base_delay * 2 ** (attempt - 1),
        )


def parse_retry_after(
    value: str | None,
    *,
    now: datetime | None = None,
) -> float | None:
    """Parse Retry-After seconds or HTTP date."""

    if value is None:
        return None

    value = value.strip()

    if value.isascii() and value.isdigit():
        return float(value)

    try:
        target = parsedate_to_datetime(value)

        if target.tzinfo is None:
            target = target.replace(tzinfo=timezone.utc)

        current = now or datetime.now(timezone.utc)

        return max(
            0.0,
            (target - current).total_seconds(),
        )

    except (ValueError, TypeError, OverflowError):
        return None


def retry_events(
    open_stream: Callable[[], Generator[T, None, None]],
    *,
    policy: RetryPolicy = RetryPolicy(),
    sleep: Callable[[float], None] = time.sleep,
    jitter: Callable[[float, float], float] = random.uniform,
    on_retry: Callable[[int, float, str], None] | None = None,
) -> Generator[T, None, None]:
    """Retry eligible failures before any event is emitted."""

    for attempt in range(1, policy.max_attempts + 1):

        emitted = False

        try:
            with closing(open_stream()) as events:

                for event in events:
                    emitted = True
                    yield event

            return

        except RetryableLLMError as exc:

            if emitted or attempt >= policy.max_attempts:
                raise

            delay = jitter(
                0.0,
                policy.delay_limit(attempt),
            )

            if exc.retry_after is not None:

                if exc.retry_after > policy.max_delay:
                    raise

                delay = max(delay, exc.retry_after)

            if on_retry is not None:
                on_retry(
                    attempt + 1,
                    delay,
                    exc.reason,
                )

            sleep(delay)
