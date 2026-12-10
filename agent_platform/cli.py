"""Command-line interface for the Agent platform."""

import httpx

from agent_platform.config import ConfigError, load_config

from agent_platform.llm.client import LLMClient, LLMError

from agent_platform.memory.conversation import (
    ConversationMemory,
)


def main() -> None:
    """Run a multi-turn conversation."""

    print("=" * 50)
    print("Welcome to Enterprise Agent Platform")
    print("Version: 0.1.0")
    print("=" * 50)

    try:
        config = load_config()

        memory = ConversationMemory(
            system_prompt=(
                "You are a helpful AI assistant."
            ),
            max_turns=5,
        )

        print("Model:", config.model)
        print("Commands: /clear, /history, /exit")

        with httpx.Client(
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

                messages = memory.build_messages(
                    question
                )

                try:
                    answer = llm.chat(messages)

                except LLMError as exc:
                    print("Error:", exc)
                    continue

                memory.add_turn(
                    question,
                    answer,
                )

                print("Assistant:", answer)

    except (ConfigError, LLMError) as exc:
        print("Error:", exc)
        raise SystemExit(1) from None

    except (KeyboardInterrupt, EOFError):
        pass

    print("\nApplication exited.")
