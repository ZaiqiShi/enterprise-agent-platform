import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_platform.config import (
    ConfigError,
    PROJECT_ROOT,
    load_config,
)


class TestConfig(unittest.TestCase):

    def setUp(self):
        self.temp_dir = TemporaryDirectory(
            dir=PROJECT_ROOT
        )

        self.addCleanup(self.temp_dir.cleanup)

        self.config_path = (
            Path(self.temp_dir.name) / ".env"
        )

    def test_load_config(self):
        self.config_path.write_text(
            "LLM_API_KEY=fake-key-for-test\n"
            "LLM_BASE_URL=https://example.com/v1\n"
            "LLM_MODEL=qwen\n",
            encoding="utf-8",
        )

        config = load_config(self.config_path)

        self.assertEqual(config.model, "qwen")
        self.assertEqual(config.timeout, 60.0)
        self.assertEqual(config.temperature, 0.7)

        self.assertNotIn(
            "fake-key-for-test",
            repr(config),
        )

    def test_missing_file(self):
        with self.assertRaises(ConfigError):
            load_config(self.config_path)

    def test_missing_api_key(self):
        self.config_path.write_text(
            "LLM_MODEL=qwen\n",
            encoding="utf-8",
        )

        with self.assertRaises(ConfigError):
            load_config(self.config_path)

    def test_invalid_timeout(self):
        self.config_path.write_text(
            "LLM_API_KEY=fake-key-for-test\n"
            "LLM_BASE_URL=https://example.com/v1\n"
            "LLM_MODEL=qwen\n"
            "LLM_TIMEOUT=-10\n",
            encoding="utf-8",
        )

        with self.assertRaises(ConfigError):
            load_config(self.config_path)

    def test_environment_is_not_modified(self):
        self.config_path.write_text(
            "LLM_API_KEY=fake-key-for-test\n"
            "LLM_BASE_URL=https://example.com/v1\n"
            "LLM_MODEL=qwen\n",
            encoding="utf-8",
        )

        with patch.dict(os.environ, clear=True):
            load_config(self.config_path)

            self.assertNotIn(
                "LLM_API_KEY",
                os.environ,
            )


if __name__ == "__main__":
    unittest.main()
