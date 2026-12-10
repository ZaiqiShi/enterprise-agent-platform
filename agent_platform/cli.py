"""Command-line interface for the Agent platform."""

import httpx

from agent_platform.config import (
    ConfigError,
    load_config,
)

from agent_platform.llm.client import (
    LLMClient,
    LLMError,
)


def main() -> None:
    """Run a single-turn conversation."""

    print("=" * 50)
    print("Welcome to Enterprise Agent Platform")
    print("Version: 0.1.0")
    print("=" * 50)

    try:
        config = load_config()

        print("Model:", config.model)

        question = input("User: ").strip()

        if not question:
            print("Empty input.")
            return

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful AI assistant."
                ),
            },
            {
                "role": "user",
                "content": question,
            },
        ]

        with httpx.Client(
            timeout=config.timeout,
            trust_env=False,
            follow_redirects=False,
        ) as http_client:

            llm = LLMClient(
                config=config,
                http_client=http_client,
            )

            answer = llm.chat(messages)

            print("Assistant:", answer)

    except (ConfigError, LLMError) as exc:
        print("Error:", exc)
        raise SystemExit(1) from None

    except (KeyboardInterrupt, EOFError):
        print("\nApplication exited.")
