"""
Generic helpers: logging setup, retry helpers, etc.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from loguru import logger

from app.config import get_settings


def setup_logging() -> None:
    """Configure loguru: stdout + rotating file."""
    settings = get_settings()
    log_path = settings.logs_path / "app.log"

    logger.remove()
    logger.add(
        sys.stdout,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
            "<level>{message}</level>"
        ),
        level="INFO",
        colorize=True,
    )
    logger.add(
        str(log_path),
        rotation="10 MB",
        retention="7 days",
        compression="zip",
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
    )


def safe_run(func, *args: Any, default: Any = None, **kwargs: Any) -> Any:
    """Run func; on exception, log and return default."""
    try:
        return func(*args, **kwargs)
    except Exception as exc:  # pragma: no cover
        logger.exception(f"safe_run failed for {func.__name__}: {exc}")
        return default
