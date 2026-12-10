import unittest

import httpx

from agent_platform.config import LLMConfig
from agent_platform.llm.client import LLMClient
from agent_platform.llm.models import TokenUsage


class TestTokenUsage(unittest.TestCase):

    def test_parse_usage(self):
        usage = TokenUsage.from_api({
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "completion_tokens_details": {
                "reasoning_tokens": 20,
            },
            "prompt_tokens_details": {
                "cached_tokens": 30,
            },
        })

        self.assertEqual(usage.prompt_tokens, 100)
        self.assertEqual(usage.completion_tokens, 50)
        self.assertEqual(usage.total_tokens, 150)
        self.assertEqual(usage.reasoning_tokens, 20)
        self.assertEqual(usage.cached_tokens, 30)

    def test_missing_usage(self):
        usage = TokenUsage.from_api(None)

        self.assertIsNone(usage.total_tokens)
        self.assertIsNone(usage.reasoning_tokens)

    def test_invalid_usage(self):
        usage = TokenUsage.from_api({
            "prompt_tokens": -1,
            "completion_tokens": "50",
            "total_tokens": True,
        })

        self.assertIsNone(usage.prompt_tokens)
        self.assertIsNone(usage.completion_tokens)
        self.assertIsNone(usage.total_tokens)

    def test_chat_with_usage(self):

        def handler(request):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": "Hello"
                            }
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 20,
                        "completion_tokens": 10,
                        "total_tokens": 30,
                    },
                },
            )

        config = LLMConfig(
            api_key="fake-key-for-test",
            base_url="https://example.com/v1",
            model="test-model",
        )

        with httpx.Client(
            transport=httpx.MockTransport(handler),
            trust_env=False,
        ) as http_client:

            client = LLMClient(config, http_client)

            messages = [
                {"role": "user", "content": "Hi"}
            ]

            result = client.chat_with_usage(messages)

            self.assertEqual(result.content, "Hello")
            self.assertEqual(result.usage.total_tokens, 30)

            # Verify backward compatibility.
            self.assertEqual(client.chat(messages), "Hello")


if __name__ == "__main__":
    unittest.main()
