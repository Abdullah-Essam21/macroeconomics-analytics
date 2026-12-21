"""Logging helpers with UTC timestamps and a namespaced hierarchy.

All platform loggers live under ``egypt_macro.*`` so a single configuration call
in the CLI controls every module.  Log records are written to stderr and never
include secret values (see :func:`egypt_macro.http.redact_url`).
"""

from __future__ import annotations

import logging
import os
import sys
import time
from typing import TextIO

from egypt_macro.config import ConfigError

__all__ = ["LOGGER_NAMESPACE", "configure_logging", "get_logger"]

LOGGER_NAMESPACE = "egypt_macro"
_FORMAT = "%(asctime)sZ %(levelname)-8s %(name)s :: %(message)s"
_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"


class _UtcFormatter(logging.Formatter):
    """Formatter that renders timestamps in UTC regardless of local timezone."""

    converter = time.gmtime  # type: ignore[assignment]


def _resolve_level(level: str | int | None) -> int:
    if level is None:
        level = os.environ.get("EGYPT_MACRO_LOG_LEVEL", "INFO")
    if isinstance(level, int):
        return level
    name = str(level).strip().upper()
    resolved = logging.getLevelName(name)
    if not isinstance(resolved, int):
        raise ConfigError(f"Unknown log level {level!r}")
    return resolved


def configure_logging(
    level: str | int | None = None, *, stream: TextIO | None = None
) -> logging.Logger:
    """Configure the ``egypt_macro`` logger (idempotent)."""
    logger = logging.getLogger(LOGGER_NAMESPACE)
    logger.setLevel(_resolve_level(level))
    logger.propagate = False
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(_UtcFormatter(_FORMAT, datefmt=_DATE_FORMAT))
    logger.handlers.clear()
    logger.addHandler(handler)
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a logger under the ``egypt_macro`` namespace."""
    if name == LOGGER_NAMESPACE or name.startswith(f"{LOGGER_NAMESPACE}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{LOGGER_NAMESPACE}.{name}")
