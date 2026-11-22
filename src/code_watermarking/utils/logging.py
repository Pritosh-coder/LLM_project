"""Logging entry point for experiment commands."""

import logging


def configure_logging(level: int = logging.INFO) -> None:
    """Configure basic timestamped console logging."""
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s")
