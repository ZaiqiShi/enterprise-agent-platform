import json
import unittest

import httpx

from agent_platform.config import LLMConfig
from agent_platform.llm.client import (
    LLMClient,
    LLMError,
)


class TestLLMClient(unittest.TestCase):

    def setUp(self):
        self.config = LLMConfig(
            api_key="fake-key-for-test",
            base_url="https://example.com/v1",
            model="test-model",
        )

        self.messages = [
            {
                "role": "user",
                "content": "Hello",
            }
        ]

    def make_client(self, handler):

        transport = httpx.MockTransport(handler)

        client = httpx.Client(
            transport=transport,
            trust_env=False,
        )

        self.addCleanup(client.close)

        return LLMClient(
            config=self.config,
            http_client=client,
        )

    def test_successful_chat(self):

        def handler(request):

            self.assertEqual(
                request.method,
                "POST",
            )

            self.assertEqual(
                request.url.path,
                "/v1/chat/completions",
            )

            self.assertEqual(
                request.headers["Authorization"],
                "Bearer fake-key-for-test",
            )

            payload = json.loads(request.content)

            self.assertEqual(
                payload["model"],
                "test-model",
            )

            self.assertEqual(
                payload["messages"],
                self.messages,
            )

            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": "Hello from LLM"
                            }
                        }
                    ]
                },
            )

        client = self.make_client(handler)

        result = client.chat(self.messages)

        self.assertEqual(
            result,
            "Hello from LLM",
        )

    def test_unauthorized(self):

        def handler(request):
            return httpx.Response(401)

        client = self.make_client(handler)

        with self.assertRaisesRegex(LLMError, "401"):
            client.chat(self.messages)

    def test_rate_limit(self):

        def handler(request):
            return httpx.Response(429)

        client = self.make_client(handler)

        with self.assertRaisesRegex(LLMError, "429"):
            client.chat(self.messages)

    def test_invalid_response(self):

        def handler(request):
            return httpx.Response(
                200,
                json={"unexpected": "data"},
            )

        client = self.make_client(handler)

        with self.assertRaisesRegex(
            LLMError,
            "Invalid LLM response",
        ):
            client.chat(self.messages)

    def test_timeout(self):

        def handler(request):
            raise httpx.ReadTimeout(
                "Simulated timeout",
                request=request,
            )

        client = self.make_client(handler)

        with self.assertRaisesRegex(
            LLMError,
            "timed out",
        ):
            client.chat(self.messages)


if __name__ == "__main__":
    unittest.main()
