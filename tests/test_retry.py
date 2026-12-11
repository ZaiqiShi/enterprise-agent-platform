import unittest

from datetime import datetime, timezone

import httpx

from agent_platform.config import LLMConfig
from agent_platform.llm.client import LLMClient, LLMError

from agent_platform.llm.retry import (
    RetryPolicy,
    RetryableLLMError,
    parse_retry_after,
    retry_events,
)

from agent_platform.llm.streaming import (
    TextDelta,
    stream_chat,
)


SUCCESS_STREAM = (
    'data: {"choices":[{"delta":'
    '{"content":"Hello"}}]}\n\n'
    'data: {"choices":[{"delta":{},'
    '"finish_reason":"stop"}]}\n\n'
    'data: [DONE]\n\n'
)


def success_response():

    return httpx.Response(
        200,
        headers={
            "Content-Type": "text/event-stream",
        },
        text=SUCCESS_STREAM,
    )


class TestRetry(unittest.TestCase):

    def setUp(self):
        self.calls = []
        self.waits = []
        self.retries = []

    def make_operation(self, handler):

        def wrapped(request):
            self.calls.append(request.method)

            return handler(
                len(self.calls),
                request,
            )

        config = LLMConfig(
            api_key="fake-key-for-test",
            base_url="https://example.com/v1",
            model="test-model",
        )

        http_client = httpx.Client(
            transport=httpx.MockTransport(wrapped),
            trust_env=False,
        )

        self.addCleanup(http_client.close)

        llm = LLMClient(config, http_client)

        return lambda: stream_chat(
            llm,
            [{"role": "user", "content": "Hi"}],
        )

    def run_retry(self, operation):

        return list(retry_events(
            operation,
            sleep=self.waits.append,
            jitter=lambda low, high: high,
            on_retry=lambda *args: self.retries.append(args),
        ))

    def test_connect_retry(self):

        def handler(attempt, request):

            if attempt == 1:
                raise httpx.ConnectError(
                    "mock failure",
                    request=request,
                )

            return success_response()

        operation = self.make_operation(handler)

        self.assertEqual(
            self.run_retry(operation),
            [TextDelta("Hello")],
        )

        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.waits, [0.5])

    def test_rate_limit_retry_after(self):

        def handler(attempt, request):

            if attempt == 1:
                return httpx.Response(
                    429,
                    headers={"Retry-After": "3"},
                )

            return success_response()

        operation = self.make_operation(handler)

        self.run_retry(operation)

        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.waits, [3.0])

        self.assertEqual(
            self.retries,
            [(2, 3.0, "rate_limited")],
        )

    def test_unauthorized_not_retried(self):

        operation = self.make_operation(
            lambda attempt, request: httpx.Response(401)
        )

        with self.assertRaisesRegex(LLMError, "401"):
            self.run_retry(operation)

        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.waits, [])

    def test_read_timeout_not_retried(self):

        def handler(attempt, request):

            raise httpx.ReadTimeout(
                "mock timeout",
                request=request,
            )

        operation = self.make_operation(handler)

        with self.assertRaises(LLMError):
            self.run_retry(operation)

        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.waits, [])

    def test_max_attempts(self):

        operation = self.make_operation(
            lambda attempt, request: httpx.Response(429)
        )

        with self.assertRaises(RetryableLLMError):
            self.run_retry(operation)

        self.assertEqual(len(self.calls), 3)
        self.assertEqual(self.waits, [0.5, 1.0])

    def test_retry_after_exceeds_limit(self):

        operation = self.make_operation(
            lambda attempt, request: httpx.Response(
                429,
                headers={"Retry-After": "60"},
            )
        )

        with self.assertRaises(RetryableLLMError):
            self.run_retry(operation)

        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.waits, [])

    def test_no_retry_after_event(self):

        def operation():

            self.calls.append("stream")

            yield TextDelta("Partial answer")

            raise RetryableLLMError(
                "mock failure",
                reason="connect_error",
            )

        events = retry_events(
            operation,
            sleep=self.waits.append,
        )

        self.assertEqual(
            next(events),
            TextDelta("Partial answer"),
        )

        with self.assertRaises(RetryableLLMError):
            next(events)

        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.waits, [])

    def test_retry_after_date(self):

        now = datetime(
            2026, 12, 11, 10, 0, 0,
            tzinfo=timezone.utc,
        )

        self.assertEqual(
            parse_retry_after(
                "Fri, 11 Dec 2026 10:00:05 GMT",
                now=now,
            ),
            5.0,
        )

        self.assertEqual(
            parse_retry_after("5"),
            5.0,
        )

        self.assertIsNone(
            parse_retry_after("invalid")
        )

    def test_invalid_policy(self):

        with self.assertRaises(ValueError):
            RetryPolicy(max_attempts=0)

        with self.assertRaises(ValueError):
            RetryPolicy(base_delay=-1)

        with self.assertRaises(ValueError):
            RetryPolicy(max_delay=float("inf"))

    def test_cleanup_before_retry(self):

        lifecycle = []

        def operation():

            self.calls.append("stream")
            lifecycle.append("open")

            try:
                if len(self.calls) == 1:

                    raise RetryableLLMError(
                        "mock failure",
                        reason="connect_error",
                    )

                yield TextDelta("Hello")

            finally:
                lifecycle.append("close")

        list(retry_events(
            operation,
            sleep=lambda delay: lifecycle.append("sleep"),
        ))

        self.assertEqual(
            lifecycle,
            ["open", "close", "sleep", "open", "close"],
        )


if __name__ == "__main__":
    unittest.main()
