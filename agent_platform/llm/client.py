"""OpenAI-compatible language model client."""

from urllib.parse import urlsplit

import httpx

from agent_platform.config import LLMConfig
from agent_platform.llm.models import ChatResult, TokenUsage


class LLMError(Exception):
    """Raised when an LLM request fails."""


class LLMClient:
    """Synchronous text-only language model client."""

    def __init__(
        self,
        config: LLMConfig,
        http_client: httpx.Client,
    ) -> None:

        self.config = config
        self.http_client = http_client

        try:
            url = urlsplit(config.base_url)

            if (
                url.scheme != "https"
                or not url.hostname
                or url.username is not None
                or url.password is not None
                or url.query
                or url.fragment
            ):
                raise ValueError

        except ValueError:
            raise LLMError(
                "Invalid HTTPS model service URL."
            ) from None

        self.endpoint = (
            config.base_url.rstrip("/")
            + "/chat/completions"
        )

    def chat(
        self,
        messages: list[dict[str, str]],
    ) -> str:
        """Return only the model response text."""

        return self.chat_with_usage(messages).content

    def chat_with_usage(
        self,
        messages: list[dict[str, str]],
    ) -> ChatResult:
        """Return response text and token usage."""

        headers = {
            "Authorization": (
                f"Bearer {self.config.api_key}"
            ),
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "stream": False,
        }

        try:
            response = self.http_client.post(
                self.endpoint,
                headers=headers,
                json=payload,
            )

            response.raise_for_status()

        except httpx.TimeoutException:
            raise LLMError(
                "LLM request timed out."
            ) from None

        except httpx.HTTPStatusError as exc:
            raise LLMError(
                f"LLM HTTP error: "
                f"{exc.response.status_code}"
            ) from None

        except httpx.RequestError:
            raise LLMError(
                "Failed to connect to model service."
            ) from None

        try:
            data = response.json()

            content = data["choices"][0]["message"]["content"]

            if not isinstance(content, str):
                raise TypeError

            if not content.strip():
                raise ValueError

            usage = TokenUsage.from_api(
                data.get("usage")
            )

            return ChatResult(
                content=content,
                usage=usage,
            )

        except (
            ValueError,
            KeyError,
            IndexError,
            TypeError,
        ):
            raise LLMError(
                "Invalid LLM response format."
            ) from None
