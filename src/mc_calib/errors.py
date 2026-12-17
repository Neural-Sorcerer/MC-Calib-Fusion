"""Errors of the toolbox."""
from __future__ import annotations

__all__ = ["CalibrationError"]


class CalibrationError(Exception):
    """Wrong config or data: the calibration cannot continue, the message says what to fix."""
