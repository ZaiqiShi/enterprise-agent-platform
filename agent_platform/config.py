"""Configuration management for the Agent platform."""

import math
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CONFIG_PATH = PROJECT_ROOT / ".env"


class ConfigError(Exception):
    """Raised when application configuration is invalid."""


@dataclass(frozen=True)
class LLMConfig:
    """Configuration for the language model client."""

    api_key: str = field(repr=False)
    base_url: str
    model: str
    temperature: float = 0.7
    timeout: float = 60.0


def load_config(
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> LLMConfig:
    """Load and validate configuration from a private file."""

    if not config_path.is_file():
        raise ConfigError("Configuration file does not exist.")

    values = dotenv_values(
        config_path,
        interpolate=False,
    )

    def require(key: str) -> str:
        value = values.get(key)

        if value is None or not value.strip():
            raise ConfigError(
                f"Missing required configuration: {key}"
            )

        return value.strip()

    api_key = require("LLM_API_KEY")
    base_url = require("LLM_BASE_URL")
    model = require("LLM_MODEL")

    try:
        temperature = float(
            values.get("LLM_TEMPERATURE", "0.7")
        )

        timeout = float(
            values.get("LLM_TIMEOUT", "60.0")
        )

    except (ValueError, TypeError) as exc:
        raise ConfigError(
            "Invalid numeric configuration."
        ) from exc

    if not 0.0 <= temperature <= 2.0:
        raise ConfigError(
            "Temperature must be between 0 and 2."
        )

    if not math.isfinite(timeout) or timeout <= 0:
        raise ConfigError(
            "Timeout must be finite and greater than 0."
        )

    return LLMConfig(
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=temperature,
        timeout=timeout,
    )
