"""
Console Output
==============

Makes the log easy to read: colored titles of the steps, details under them.
"""
from __future__ import annotations

# === Standard Libraries ===
import logging
import os
import sys


__all__ = ["RESULT", "SEPARATOR", "TITLE", "setup_console"]

# Own log levels, each one has its color: log.log(TITLE, "Step 1/6: ...")
TITLE = logging.INFO + 5    # title of a step
RESULT = logging.INFO + 6   # the most important number

# Horizontal line between the steps and the conclusion
SEPARATOR = "\n" + "─" * 70

RESET = "\033[0m"
COLORS = {
    logging.DEBUG: "\033[90m",      # gray
    TITLE: "\033[1;36m",            # bold cyan
    RESULT: "\033[1;92m",           # bold bright green
    logging.WARNING: "\033[33m",    # yellow
    logging.ERROR: "\033[1;31m",    # bold red
}


class _ConsoleFormatter(logging.Formatter):
    """Title: empty line before it and the time. Everything else: small indent."""

    def __init__(self, use_colors: bool) -> None:
        """Initialize with or without colors."""
        super().__init__(datefmt="%H:%M:%S")
        self.use_colors = use_colors

    def format(self, record: logging.LogRecord) -> str:
        """Convert a log record to text."""
        text = super().format(record)
        if record.levelno >= logging.WARNING:
            text = f"{record.levelname}: {text}"
        if self.use_colors and record.levelno in COLORS:
            text = f"{COLORS[record.levelno]}{text}{RESET}"

        if record.levelno == TITLE:
            return f"\n[{self.formatTime(record, self.datefmt)}] {text}"
        return f"  {text}"


def setup_console(verbose: bool) -> None:
    """
    Configure the log of the program.

    Args:
        verbose: True to show also the details of each optimization
    """
    # Colors only in a terminal: in a file they would be garbage. NO_COLOR is a common way to switch them off
    use_colors = sys.stderr.isatty() and "NO_COLOR" not in os.environ
    handler = logging.StreamHandler()
    handler.setFormatter(_ConsoleFormatter(use_colors))
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, handlers=[handler])
