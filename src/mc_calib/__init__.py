"""MC-Calib in pure Python: calibration of multi-camera systems with ChArUco boards."""
from __future__ import annotations

# === Local ===
from mc_calib.config import CalibrationConfig
from mc_calib.pipeline import Calibration

__all__ = ["Calibration", "CalibrationConfig"]
