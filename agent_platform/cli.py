"""Command-line interface for the Agent platform."""

from contextlib import closing
from time import perf_counter
from uuid import uuid4

import logging

import httpx

from agent_platform.llm.retry import retry_events

from agent_platform.config import ConfigError, load_config
from agent_platform.observability import session_logger
from agent_platform.llm.client import LLMClient, LLMError
from agent_platform.llm.models import ChatResult, TokenUsage

from agent_platform.llm.streaming import (
    TextDelta,
    UsageEvent,
    stream_chat,
)

from agent_platform.memory.budget import (
    ContextBudgetError,
    estimate_messages,
)

from agent_platform.memory.conversation import (
    ConversationMemory,
)


def stream_answer(
    llm: LLMClient,
    messages: list[dict[str, str]],
    *,
    logger: logging.Logger,
    request_id: str,
) -> ChatResult:
    """Display streamed text and collect the result."""

    parts: list[str] = []
    usage = TokenUsage()

    started_at = perf_counter()
    first_text_at: float | None = None

    print("Assistant: ", end="", flush=True)

    def log_retry(attempt, delay, reason):
        logger.warning(
            "request_retry",
            extra={
                "request_id": request_id,
                "attempt": attempt,
                "delay_ms": round(delay * 1000, 2),
                "retry_reason": reason,
            },
        )

    try:
        with closing(
            retry_events(
                lambda: stream_chat(llm, messages),
                on_retry=log_retry,
            )
        ) as events:

            for event in events:

                if isinstance(event, TextDelta):

                    if first_text_at is None:
                        first_text_at = perf_counter()

                    parts.append(event.content)

                    print(
                        event.content,
                        end="",
                        flush=True,
                    )

                elif isinstance(event, UsageEvent):
                    usage = event.usage

    finally:
        print()

    elapsed = perf_counter() - started_at

    if first_text_at is not None:
        first_text_latency = first_text_at - started_at

        print(
            f"[Latency] First text: "
            f"{first_text_latency:.3f}s, "
            f"Total: {elapsed:.3f}s"
        )

    return ChatResult(
        content="".join(parts),
        usage=usage,
    )


def main() -> None:

    print("=" * 50)
    print("Welcome to Enterprise Agent Platform")
    print("Version: 0.1.0")
    print("=" * 50)

    try:
        config = load_config()

        memory = ConversationMemory(
            system_prompt="You are a helpful AI assistant.",
            max_turns=5,
            max_input_units=6000,
        )

        print("Model:", config.model)
        print("Mode: Streaming")
        print("Commands: /clear, /history, /exit")

        with session_logger() as logger, httpx.Client(
            timeout=config.timeout,
            trust_env=False,
            follow_redirects=False,
        ) as http_client:

            llm = LLMClient(
                config=config,
                http_client=http_client,
            )

            while True:

                question = input("\nUser: ").strip()

                if not question:
                    continue

                if question == "/exit":
                    break

                if question == "/clear":
                    memory.clear()
                    print("Conversation history cleared.")
                    continue

                if question == "/history":
                    print("Stored turns:", len(memory))
                    continue

                request_id = uuid4().hex
                request_started_at = perf_counter()

                print("[Request ID]", request_id)

                logger.info(
                    "request_started",
                    extra={"request_id": request_id},
                )

                try:
                    messages = memory.build_messages(
                        question
                    )

                    print(
                        f"[Context] Estimated units: "
                        f"{estimate_messages(messages)}/"
                        f"{memory.max_input_units}"
                    )

                    result = stream_answer(
                        llm,
                        messages,
                        logger=logger,
                        request_id=request_id,
                    )

                except (LLMError, ContextBudgetError) as exc:

                    log_method = (
                        logger.warning
                        if isinstance(exc, ContextBudgetError)
                        else logger.error
                    )

                    log_method(
                        "request_failed",
                        extra={
                            "request_id": request_id,
                            "error_type": type(exc).__name__,
                            "latency_ms": round(
                                (perf_counter() - request_started_at)
                                * 1000, 2
                            ),
                        },
                    )

                    print("Error:", exc)
                    continue

                except KeyboardInterrupt:
                    logger.info(
                        "request_cancelled",
                        extra={"request_id": request_id},
                    )
                    raise

                memory.add_turn(
                    question,
                    result.content,
                )

                usage = result.usage

                logger.info(
                    "request_succeeded",
                    extra={
                        "request_id": request_id,
                        "latency_ms": round(
                            (perf_counter() - request_started_at)
                            * 1000, 2
                        ),
                        "context_units": estimate_messages(messages),
                        "prompt_tokens": usage.prompt_tokens,
                        "completion_tokens": usage.completion_tokens,
                        "total_tokens": usage.total_tokens,
                        "reasoning_tokens": usage.reasoning_tokens,
                        "cached_tokens": usage.cached_tokens,
                    },
                )

                print(
                    f"[Tokens] Input: {usage.prompt_tokens}, "
                    f"Output: {usage.completion_tokens}, "
                    f"Total: {usage.total_tokens}, "
                    f"Reasoning: {usage.reasoning_tokens}, "
                    f"Cached: {usage.cached_tokens}"
                )

    except (ConfigError, LLMError) as exc:
        print("Error:", exc)
        raise SystemExit(1) from None

    except (KeyboardInterrupt, EOFError):
        pass

    print("\nApplication exited.")
