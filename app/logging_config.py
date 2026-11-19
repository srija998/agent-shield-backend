"""Logging setup shared by the API and the Temporal worker.

Everything goes to stdout (where Docker / Kubernetes collect it). LOG_LEVEL sets the
level; LOG_FORMAT=json switches to one JSON object per line for log collectors.
"""
import json
import logging
import sys
from datetime import datetime, timezone

from app.config import LOG_FORMAT, LOG_LEVEL


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def configure_logging() -> None:
    """Idempotent: safe to call from every entry point."""
    root = logging.getLogger()
    if getattr(root, "_agentshield_configured", False):
        return
    handler = logging.StreamHandler(sys.stdout)
    if LOG_FORMAT == "json":
        handler.setFormatter(_JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)-7s [%(name)s] %(message)s")
        )
    root.handlers = [handler]
    root.setLevel(LOG_LEVEL)
    root._agentshield_configured = True  # type: ignore[attr-defined]
