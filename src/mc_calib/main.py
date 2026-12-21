"""
Command Line
============

    python -m mc_calib calibrate configs/calib_param_gaze_lab_main.yml
    python -m mc_calib create-boards configs/backup/charuco_generate.yml
"""
from __future__ import annotations

# === Standard Libraries ===
import argparse
import logging
import sys
from pathlib import Path

# === Local ===
from mc_calib.config import CalibrationConfig
from mc_calib.console import setup_console
from mc_calib.errors import CalibrationError
from mc_calib.files.board_images import save_board_images
from mc_calib.pipeline import Calibration


__all__ = ["main"]

log = logging.getLogger(__name__)


def main() -> None:
    """Read the command and run it."""
    parser = argparse.ArgumentParser(prog="mc_calib", description="Calibration of multi-camera systems")
    commands = parser.add_subparsers(dest="command", required=True)

    calibrate = commands.add_parser("calibrate", help="Calibrate the cameras")
    calibrate.add_argument("config", type=Path, help="Path to the YAML config")
    calibrate.add_argument("-v", "--verbose", action="store_true", help="Show the details of each optimization")

    create_boards = commands.add_parser("create-boards", help="Generate the ChArUco boards for printing")
    create_boards.add_argument("config", type=Path, help="Path to the YAML config")
    create_boards.add_argument(
        "-o", "--output",
        type=Path,
        default=Path("charuco_boards"),
        help="Folder for the images",
    )
    args = parser.parse_args()

    setup_console(verbose=getattr(args, "verbose", False))
    try:
        if args.command == "calibrate":
            Calibration(CalibrationConfig.load(args.config)).run()
        else:
            save_board_images(args.config, args.output)
    except CalibrationError as error:
        log.error("%s", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
