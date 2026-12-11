import json
import stat
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory

from agent_platform.config import PROJECT_ROOT
from agent_platform.observability import session_logger


class TestObservability(unittest.TestCase):

    def setUp(self):
        self.temp = TemporaryDirectory(
            dir=PROJECT_ROOT
        )

        self.addCleanup(self.temp.cleanup)

        self.log_dir = Path(self.temp.name) / "logs"
        self.log_file = self.log_dir / "agent.jsonl"

    def read_logs(self):
        return [
            json.loads(line)
            for line in self.log_file.read_text(
                encoding="utf-8"
            ).splitlines()
        ]

    def test_structured_logging(self):
        with session_logger(self.log_dir) as logger:
            logger.info(
                "request_succeeded",
                extra={
                    "request_id": "request-001",
                    "total_tokens": 50,
                    "latency_ms": 120.5,
                },
            )

        record = self.read_logs()[0]

        self.assertEqual(record["level"], "INFO")
        self.assertEqual(
            record["event"],
            "request_succeeded",
        )
        self.assertEqual(
            record["request_id"],
            "request-001",
        )
        self.assertEqual(record["total_tokens"], 50)
        self.assertIn("timestamp", record)

    def test_sensitive_fields_excluded(self):
        with session_logger(self.log_dir) as logger:
            logger.info(
                "request_started",
                extra={
                    "request_id": "request-002",
                    "api_key": "fake-secret-key",
                    "prompt": "private-prompt",
                },
            )

            logger.error(
                "private-raw-error-message"
            )

        raw = self.log_file.read_text(
            encoding="utf-8"
        )

        self.assertNotIn("fake-secret-key", raw)
        self.assertNotIn("private-prompt", raw)
        self.assertNotIn(
            "private-raw-error-message",
            raw,
        )

    def test_log_level(self):
        with session_logger(self.log_dir) as logger:
            logger.debug("request_started")
            logger.info("request_succeeded")

        records = self.read_logs()

        self.assertEqual(len(records), 1)
        self.assertEqual(
            records[0]["level"],
            "INFO",
        )

    def test_log_rotation(self):
        with session_logger(
            self.log_dir,
            max_bytes=300,
            backup_count=2,
        ) as logger:

            for i in range(20):
                logger.info(
                    "request_started",
                    extra={
                        "request_id": f"request-{i}"
                    },
                )

        self.assertTrue(self.log_file.exists())

        self.assertTrue(
            (self.log_dir / "agent.jsonl.1").exists()
        )

        self.assertTrue(
            (self.log_dir / "agent.jsonl.2").exists()
        )

        self.assertFalse(
            (self.log_dir / "agent.jsonl.3").exists()
        )

    def test_resource_cleanup(self):
        with session_logger(self.log_dir) as logger:
            self.assertEqual(len(logger.handlers), 1)
            handler = logger.handlers[0]
            logger.info("request_started")

        self.assertEqual(len(logger.handlers), 0)
        self.assertIsNone(handler.stream)

    def test_private_log_directory(self):
        with session_logger(self.log_dir):
            mode = stat.S_IMODE(
                self.log_dir.stat().st_mode
            )

            self.assertEqual(mode, 0o700)


if __name__ == "__main__":
    unittest.main()
