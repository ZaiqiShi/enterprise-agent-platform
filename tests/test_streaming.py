import json
import unittest

import httpx

from agent_platform.config import LLMConfig
from agent_platform.llm.client import LLMClient, LLMError
from agent_platform.llm.sse import iter_sse_data

from agent_platform.llm.streaming import (
    TextDelta,
    UsageEvent,
    parse_chat_events,
    stream_chat,
)


SUCCESS_STREAM = (
    'data: {"choices":[{"delta":'
    '{"reasoning_content":"thinking"}}]}\n\n'
    'data: {"choices":[{"delta":'
    '{"content":"Hello"}}]}\n\n'
    'data: {"choices":[{"delta":'
    '{"content":" world"}}]}\n\n'
    'data: {"choices":[{"delta":{},'
    '"finish_reason":"stop"}]}\n\n'
    'data: {"choices":[],"usage":'
    '{"prompt_tokens":20,'
    '"completion_tokens":10,'
    '"total_tokens":30}}\n\n'
    'data: [DONE]\n\n'
)


class TestStreaming(unittest.TestCase):

    def test_sse_multiline(self):
        lines = [
            ": heartbeat",
            "event: message",
            "data: first",
            "data: second",
            "",
        ]

        self.assertEqual(
            list(iter_sse_data(lines)),
            ["first\nsecond"],
        )

    def test_parse_stream(self):
        events = list(
            parse_chat_events(
                SUCCESS_STREAM.splitlines()
            )
        )

        self.assertEqual(
            events[0],
            TextDelta("Hello"),
        )

        self.assertEqual(
            events[1],
            TextDelta(" world"),
        )

        self.assertIsInstance(
            events[2],
            UsageEvent,
        )

        self.assertEqual(
            events[2].usage.total_tokens,
            30,
        )

    def test_invalid_json(self):
        with self.assertRaises(LLMError):
            list(parse_chat_events([
                "data: invalid-json",
                "",
            ]))

    def test_interrupted_stream(self):
        lines = [
            'data: {"choices":[{"delta":'
            '{"content":"partial"}}]}',
            "",
        ]

        with self.assertRaises(LLMError):
            list(parse_chat_events(lines))

    def test_truncated_answer(self):
        lines = [
            'data: {"choices":[{"delta":'
            '{"content":"partial"},'
            '"finish_reason":"length"}]}',
            "",
            "data: [DONE]",
            "",
        ]

        with self.assertRaises(LLMError):
            list(parse_chat_events(lines))

    def test_empty_answer(self):
        lines = [
            'data: {"choices":[{"delta":{},'
            '"finish_reason":"stop"}]}',
            "",
            "data: [DONE]",
            "",
        ]

        with self.assertRaises(LLMError):
            list(parse_chat_events(lines))

    def make_client(self, handler):
        config = LLMConfig(
            api_key="fake-key-for-test",
            base_url="https://example.com/v1",
            model="test-model",
        )

        http_client = httpx.Client(
            transport=httpx.MockTransport(handler),
            trust_env=False,
        )

        self.addCleanup(http_client.close)

        return LLMClient(config, http_client)

    def test_stream_chat(self):

        def handler(request):
            payload = json.loads(request.content)

            self.assertEqual(request.method, "POST")
            self.assertTrue(payload["stream"])

            self.assertTrue(
                payload["stream_options"]["include_usage"]
            )

            return httpx.Response(
                200,
                headers={
                    "Content-Type": "text/event-stream",
                },
                text=SUCCESS_STREAM,
            )

        client = self.make_client(handler)

        events = list(stream_chat(
            client,
            [{"role": "user", "content": "Hi"}],
        ))

        self.assertEqual(len(events), 3)

    def test_http_error(self):

        def handler(request):
            return httpx.Response(401)

        client = self.make_client(handler)

        with self.assertRaisesRegex(LLMError, "401"):
            list(stream_chat(
                client,
                [{"role": "user", "content": "Hi"}],
            ))

    def test_timeout(self):

        def handler(request):
            raise httpx.ReadTimeout(
                "mock timeout",
                request=request,
            )

        client = self.make_client(handler)

        with self.assertRaisesRegex(LLMError, "timed out"):
            list(stream_chat(
                client,
                [{"role": "user", "content": "Hi"}],
            ))


if __name__ == "__main__":
    unittest.main()
