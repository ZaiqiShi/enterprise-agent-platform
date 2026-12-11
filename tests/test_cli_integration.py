"""Integration tests for the CLI application."""

import io
import json
import unittest

from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from agent_platform.cli import main
from agent_platform.config import LLMConfig, PROJECT_ROOT
from agent_platform.llm.retry import retry_events
from agent_platform.observability import session_logger


SUCCESS_STREAM = (
    'data: {"choices":[{"delta":'
    '{"content":"Hello"}}]}\n\n'
    'data: {"choices":[{"delta":{},'
    '"finish_reason":"stop"}]}\n\n'
    'data: {"choices":[],"usage":'
    '{"prompt_tokens":20,'
    '"completion_tokens":10,'
    '"total_tokens":30}}\n\n'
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


class TestCLIIntegration(unittest.TestCase):

    def setUp(self):
        self.temp = TemporaryDirectory(dir=PROJECT_ROOT)
        self.addCleanup(self.temp.cleanup)

        self.log_dir = Path(self.temp.name) / "logs"

        self.config = LLMConfig(
            api_key="fake-key-for-test",
            base_url="https://example.com/v1",
            model="test-model",
        )

        self.payloads = []

    def run_cli(self, handler, inputs):

        def transport_handler(request):
            self.payloads.append(
                json.loads(request.content)
            )

            return handler(request)

        client = httpx.Client(
            transport=httpx.MockTransport(
                transport_handler
            ),
            trust_env=False,
        )

        self.addCleanup(client.close)

        output = io.StringIO()

        def no_wait_retry(operation, **kwargs):
            return retry_events(
                operation,
                sleep=lambda delay: None,
                jitter=lambda low, high: high,
                **kwargs,
            )

        with (
            patch(
                "agent_platform.cli.load_config",
                return_value=self.config,
            ),
            patch(
                "agent_platform.cli.httpx.Client",
                return_value=client,
            ),
            patch(
                "agent_platform.cli.session_logger",
                side_effect=lambda: session_logger(
                    self.log_dir
                ),
            ),
            patch(
                "agent_platform.cli.retry_events",
                side_effect=no_wait_retry,
            ),
            patch("builtins.input", side_effect=inputs),
            redirect_stdout(output),
        ):
            main()

        records = [
            json.loads(line)
            for line in (
                self.log_dir / "agent.jsonl"
            ).read_text(
                encoding="utf-8"
            ).splitlines()
        ]

        return output.getvalue(), records

    def test_multi_turn_integration(self):

        output, records = self.run_cli(
            lambda request: success_response(),
            ["Question 1", "Question 2", "/history", "/exit"],
        )

        self.assertEqual(len(self.payloads), 2)

        messages = self.payloads[1]["messages"]

        self.assertEqual(
            [m["content"] for m in messages[1:]],
            ["Question 1", "Hello", "Question 2"],
        )

        self.assertIn("Stored turns: 2", output)

        self.assertEqual(
            records[0]["request_id"],
            records[1]["request_id"],
        )

        self.assertEqual(
            records[1]["total_tokens"],
            30,
        )

    def test_failed_request_not_stored(self):

        def handler(request):
            if len(self.payloads) == 1:
                return httpx.Response(401)

            return success_response()

        output, records = self.run_cli(
            handler,
            ["Failed question", "New question", "/history", "/exit"],
        )

        messages = self.payloads[1]["messages"]

        self.assertEqual(len(messages), 2)

        self.assertEqual(
            messages[-1]["content"],
            "New question",
        )

        self.assertIn("Stored turns: 1", output)
        self.assertEqual(
            records[1]["event"],
            "request_failed",
        )

    def test_retry_request_correlation(self):

        def handler(request):
            if len(self.payloads) == 1:
                raise httpx.ConnectError(
                    "mock connection failure",
                    request=request,
                )

            return success_response()

        output, records = self.run_cli(
            handler,
            ["Hello", "/history", "/exit"],
        )

        self.assertEqual(len(self.payloads), 2)

        self.assertEqual(
            [record["event"] for record in records],
            [
                "request_started",
                "request_retry",
                "request_succeeded",
            ],
        )

        self.assertEqual(
            len({
                record["request_id"]
                for record in records
            }),
            1,
        )

        self.assertEqual(records[1]["attempt"], 2)
        self.assertIn("Stored turns: 1", output)


if __name__ == "__main__":
    unittest.main()
