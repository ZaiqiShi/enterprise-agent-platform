"""Command-line interface for the Agent platform."""

import httpx

from agent_platform.memory.budget import (
    ContextBudgetError,
    estimate_messages,
)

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
            max_input_units=6000,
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

                try:
                    messages = memory.build_messages(
                        question
                    )

                    print(
                        f"[Context] Estimated units: "
                        f"{estimate_messages(messages)}/"
                        f"{memory.max_input_units}"
                    )

                    result = llm.chat_with_usage(messages)
                    answer = result.content

                except (LLMError, ContextBudgetError) as exc:
                    print("Error:", exc)
                    continue

                memory.add_turn(
                    question,
                    answer,
                )

                print("Assistant:", answer)

                usage = result.usage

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
