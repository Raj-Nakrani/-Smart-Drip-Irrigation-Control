"""Logging utilities for the Mean-to-Max Smart Drip Irrigation system."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional


def get_irrigation_logger(
    name: str = "jamun_irrigation",
    log_dir: Optional[str | Path] = None,
    log_filename: str = "irrigation_events.log",
) -> logging.Logger:
    """Create or retrieve a configured logger writing to stdout and optional log file."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(fmt)
        logger.addHandler(console)

    if log_dir is not None:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        target_file = (log_path / log_filename).resolve()
        has_file = any(
            isinstance(h, logging.FileHandler) and Path(h.baseFilename).resolve() == target_file
            for h in logger.handlers
        )
        if not has_file:
            fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
            fh = logging.FileHandler(target_file, mode="w", encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)

    return logger
