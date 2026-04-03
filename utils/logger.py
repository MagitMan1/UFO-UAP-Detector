"""
utils/logger.py

Configures the application-wide logger with:
  - Rotating file handler
  - Coloured console output
"""

import logging
import sys
from logging.handlers import RotatingFileHandler

import config


# Optional: simple ANSI colours for the console
COLOURS = {
    "DEBUG":    "\033[37m",    # White
    "INFO":     "\033[36m",    # Cyan
    "WARNING":  "\033[33m",    # Yellow
    "ERROR":    "\033[31m",    # Red
    "CRITICAL": "\033[35m",    # Magenta
}
RESET = "\033[0m"


class ColouredFormatter(logging.Formatter):
    def format(self, record):
        colour = COLOURS.get(record.levelname, "")
        record.levelname = f"{colour}{record.levelname}{RESET}"
        return super().format(record)


def setup_logging():
    root = logging.getLogger()
    root.setLevel(getattr(logging, config.LOG_LEVEL, logging.INFO))

    fmt_str = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    date_fmt = "%Y-%m-%d %H:%M:%S"

    # ── Console handler ───────────────────────────────────────────────
    # Force UTF-8 on Windows where the default console codec (cp1252) can't
    # encode characters outside the Latin-1 range.
    import io
    utf8_stdout = (
        io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
        if hasattr(sys.stdout, "buffer")
        else sys.stdout
    )
    console = logging.StreamHandler(utf8_stdout)
    console.setFormatter(ColouredFormatter(fmt_str, datefmt=date_fmt))
    root.addHandler(console)

    # ── Rotating file handler ─────────────────────────────────────────
    file_handler = RotatingFileHandler(
        config.LOG_FILE,
        maxBytes=config.LOG_MAX_BYTES,
        backupCount=config.LOG_BACKUP_COUNT,
    )
    file_handler.setFormatter(logging.Formatter(fmt_str, datefmt=date_fmt))
    root.addHandler(file_handler)

    # Silence noisy third-party loggers
    logging.getLogger("ultralytics").setLevel(logging.WARNING)
    logging.getLogger("yt_dlp").setLevel(logging.WARNING)
