"""Structured application logging."""

import json
import logging

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

from agent_platform.config import PROJECT_ROOT


EVENTS = {
    "request_started",
    "request_succeeded",
    "request_failed",
    "request_cancelled",
    "request_retry",
}

SAFE_FIELDS = (
    "request_id",
    "latency_ms",
    "context_units",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "reasoning_tokens",
    "cached_tokens",
    "error_type",
    "attempt",
    "delay_ms",
    "retry_reason",
)


class JsonFormatter(logging.Formatter):
    """Serialize approved log fields as JSON."""

    def format(self, record: logging.LogRecord) -> str:

        event = record.msg

        if not isinstance(event, str) or event not in EVENTS:
            event = "unclassified_event"

        data = {
            "timestamp": datetime.fromtimestamp(
                record.created,
                tz=timezone.utc,
            ).isoformat(timespec="milliseconds"),

            "level": record.levelname,
            "logger": record.name,
            "event": event,
        }

        for field in SAFE_FIELDS:
            if hasattr(record, field):
                data[field] = getattr(record, field)

        return json.dumps(
            data,
            ensure_ascii=False,
        )


@contextmanager
def session_logger(
    log_dir: Path = PROJECT_ROOT / "logs",
    *,
    max_bytes: int = 1024 * 1024,
    backup_count: int = 3,
) -> Iterator[logging.Logger]:
    """Create and close a dedicated application logger."""

    if log_dir.is_symlink():
        raise OSError("Log directory must not be a symlink.")

    log_dir.mkdir(
        mode=0o700,
        exist_ok=True,
    )

    log_dir.chmod(0o700)

    logger = logging.Logger(
        "agent_platform",
        level=logging.INFO,
    )

    logger.propagate = False

    handler = RotatingFileHandler(
        log_dir / "agent.jsonl",
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
        delay=True,
    )

    handler.setFormatter(JsonFormatter())

    logger.addHandler(handler)

    try:
        yield logger

    finally:
        logger.removeHandler(handler)
        handler.close()
