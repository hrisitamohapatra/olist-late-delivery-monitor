"""Structured JSON logging for the API.

One line of JSON per event, so logs can be grepped, shipped or loaded into a
dataframe without a parser written for prose.

### The privacy rule, enforced rather than intended

The project's licence and privacy rules say no row-level identifier may be
logged. The API already cannot receive one - `PredictRequest` forbids extra
fields and defines none - but "it cannot happen" is a claim that rots the
first time someone adds a field. So `FORBIDDEN_LOG_KEYS` is checked on every
record and an offending key is replaced with `"[redacted]"` rather than
written.

That is deliberately a belt-and-braces measure. It costs a dictionary lookup
per log line and removes a whole class of accident.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

LOGGER_NAME: str = "olist_api"

FORBIDDEN_LOG_KEYS: frozenset[str] = frozenset(
    {
        "order_id",
        "customer_id",
        "customer_unique_id",
        "seller_id",
        "product_id",
        "review_id",
    }
)
"""Keys that must never reach a log line, however they got into the payload."""

REDACTED: str = "[redacted]"


def scrub(payload: dict[str, Any]) -> dict[str, Any]:
    """Replace any forbidden key's value, recursively, leaving shape intact.

    The key is kept so that a redaction is *visible* in the logs - silently
    dropping it would make an accidental leak invisible to whoever is
    reviewing the logging code later.
    """
    cleaned: dict[str, Any] = {}
    for key, value in payload.items():
        if key.lower() in FORBIDDEN_LOG_KEYS:
            cleaned[key] = REDACTED
        elif isinstance(value, dict):
            cleaned[key] = scrub(value)
        elif isinstance(value, list):
            cleaned[key] = [
                scrub(item) if isinstance(item, dict) else item for item in value
            ]
        else:
            cleaned[key] = value
    return cleaned


class JsonFormatter(logging.Formatter):
    """Render each record as a single JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "event": record.getMessage(),
        }

        extra = getattr(record, "context", None)
        if isinstance(extra, dict):
            payload.update(scrub(extra))

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Set up the API logger. Idempotent, so repeated calls are harmless.

    Writes to stdout rather than a file: a container's logs belong on stdout
    for whatever collects them, and the API must not assume a writable disk.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)

    return logger


def log_event(logger: logging.Logger, event: str, **context: Any) -> None:
    """Log one structured event.

    Usage reads as `log_event(log, "prediction", probability=0.12, ...)`,
    which keeps the message a stable string worth grepping for while the
    varying detail stays machine-readable.
    """
    logger.info(event, extra={"context": context})


def log_warning(logger: logging.Logger, event: str, **context: Any) -> None:
    logger.warning(event, extra={"context": context})


def log_error(
    logger: logging.Logger, event: str, exc_info: bool = False, **context: Any
) -> None:
    logger.error(event, extra={"context": context}, exc_info=exc_info)
