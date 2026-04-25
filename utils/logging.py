"""Centralized logging helpers."""

import logging
import sys

from utils.config import Settings


def configure_logging(settings: Settings) -> None:
    """Configure process-wide structured-ish console logging."""

    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )


def get_logger(name: str) -> logging.Logger:
    """Return a logger by name."""

    return logging.getLogger(name)
