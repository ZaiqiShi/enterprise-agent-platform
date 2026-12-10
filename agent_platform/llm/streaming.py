"""Streaming adapter for OpenAI-compatible LLMs."""

import json

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import httpx

from agent_platform.llm.client import LLMClient, LLMError
from agent_platform.llm.models import TokenUsage
from agent_platform.llm.sse import iter_sse_data


@dataclass(frozen=True)
class TextDelta:
    """Incremental answer text."""

    content: str


@dataclass(frozen=True)
class UsageEvent:
    """Token usage reported by the provider."""

    usage: TokenUsage


StreamEvent = TextDelta | UsageEvent


def parse_chat_events(
    lines: Iterable[str],
) -> Iterator[StreamEvent]:
    """Parse chat completion events."""

    finished = False
    has_text = False

    for payload in iter_sse_data(lines):

        if payload == "[DONE]":
            if not finished or not has_text:
                raise LLMError(
                    "Stream ended without a complete answer."
                )

            return

        try:
            data = json.loads(payload)
        except ValueError:
            raise LLMError(
                "Invalid streaming JSON."
            ) from None

        if not isinstance(data, dict):
            raise LLMError("Invalid streaming response.")

        if data.get("error") is not None:
            raise LLMError("Model reported a streaming error.")

        usage = data.get("usage")

        if isinstance(usage, dict):
            yield UsageEvent(
                usage=TokenUsage.from_api(usage)
            )

        choices = data.get("choices", [])

        if not isinstance(choices, list) or len(choices) > 1:
            raise LLMError("Invalid streaming choices.")

        if not choices:
            continue

        choice = choices[0]

        if not isinstance(choice, dict):
            raise LLMError("Invalid streaming choice.")

        delta = choice.get("delta", {})

        if not isinstance(delta, dict):
            raise LLMError("Invalid streaming delta.")

        content = delta.get("content")

        # Ignore reasoning-only and metadata events.
        if content is not None:

            if not isinstance(content, str):
                raise LLMError("Invalid streaming content.")

            if content:
                has_text = has_text or bool(content.strip())

                yield TextDelta(content=content)

        finish_reason = choice.get("finish_reason")

        if finish_reason == "stop":
            finished = True

        elif finish_reason is not None:
            raise LLMError(
                "Stream stopped before a complete answer."
            )

    raise LLMError(
        "Stream interrupted before [DONE]."
    )


def stream_chat(
    llm: LLMClient,
    messages: list[dict[str, str]],
) -> Iterator[StreamEvent]:
    """Send a streaming chat request."""

    headers = {
        "Authorization": f"Bearer {llm.config.api_key}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }

    payload = {
        "model": llm.config.model,
        "messages": messages,
        "temperature": llm.config.temperature,
        "stream": True,
        "stream_options": {
            "include_usage": True,
        },
    }

    try:
        with llm.http_client.stream(
            "POST",
            llm.endpoint,
            headers=headers,
            json=payload,
            follow_redirects=False,
        ) as response:

            response.raise_for_status()

            media_type = (
                response.headers
                .get("content-type", "")
                .split(";")[0]
                .strip()
                .lower()
            )

            if media_type != "text/event-stream":
                raise LLMError(
                    "Unexpected streaming content type."
                )

            yield from parse_chat_events(
                response.iter_lines()
            )

    except httpx.TimeoutException:
        raise LLMError(
            "Streaming request timed out."
        ) from None

    except httpx.HTTPStatusError as exc:
        raise LLMError(
            f"LLM HTTP error: {exc.response.status_code}"
        ) from None

    except httpx.RequestError:
        raise LLMError(
            "Streaming connection failed."
        ) from None
