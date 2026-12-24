"""
Command Line of the Scene Tool
==============================

    python -m mc_calib.scene create-patterns configs/2026_12_01_lab_tvs_markers.yml -o tv_patterns
    python -m mc_calib.scene map configs/2026_12_01_lab_tvs_markers.yml
    python -m mc_calib.scene check configs/2026_12_01_lab_tvs_markers.yml /path/to/new_capture

Exit code of check: 0 all cameras OK, 1 a warning or a camera not checked, 2 a camera failed, 3 could not run.
"""
from __future__ import annotations

# === Standard Libraries ===
import argparse
import logging
import sys
from pathlib import Path

# === Third-Party Libraries ===
import cv2

# === Local ===
from mc_calib.console import setup_console
from mc_calib.errors import CalibrationError
from mc_calib.scene.config import PATTERNS, SceneConfig
from mc_calib.scene.health import IMAGES_FOLDER_NAME, check_scene, exit_code
from mc_calib.scene.mapping import MARKERS_FILE_NAME, map_scene
from mc_calib.scene.targets import tv_pattern_image, tv_pattern_name


__all__ = ["main"]

log = logging.getLogger(__name__)


def main() -> None:
    """Read the command and run it."""
    parser = argparse.ArgumentParser(
        prog="mc_calib.scene", description="Poses of the TVs and wall markers, health check of the cameras",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    patterns = commands.add_parser("create-patterns", help="Write the images to show full screen on the TVs")
    patterns.add_argument("config", type=Path, help="Path to the scene config")
    patterns.add_argument("-o", "--output", type=Path, default=Path("tv_patterns"), help="Folder for the images")

    scene_map = commands.add_parser("map", help="Find the TVs and wall markers, write the scene files")
    scene_map.add_argument("config", type=Path, help="Path to the scene config")
    scene_map.add_argument(
        "capture",
        type=Path,
        nargs="?",
        help="Folder with one image folder per camera, by default images_path of the config",
    )
    scene_map.add_argument(
        "-o", "--output",
        type=Path,
        help="Folder for the scene files, by default save_path of the config",
    )

    check = commands.add_parser("check", help="Check that the cameras did not move since the map")
    check.add_argument("config", type=Path, help="Path to the scene config")
    check.add_argument("capture", type=Path, help="Folder with one image folder per camera, 1-3 images each")
    check.add_argument(
        "--map",
        type=Path,
        help=f"Scene file written by `map`, by default {MARKERS_FILE_NAME} in save_path of the config",
    )
    args = parser.parse_args()

    setup_console(verbose=False)
    try:
        config = SceneConfig.load(args.config)
        if args.command == "create-patterns":
            _save_patterns(config, args.output)
        elif args.command == "map":
            capture = args.capture or config.images_path
            if capture is None:
                raise CalibrationError("No images: set \"images_path\" in the config or give the folder in the command")
            map_scene(config, capture, args.output or config.save_path)
        else:
            map_path = args.map or config.save_path / MARKERS_FILE_NAME
            statuses = check_scene(config, args.capture, map_path, config.save_path / IMAGES_FOLDER_NAME)
            sys.exit(exit_code(statuses))
    except CalibrationError as error:
        log.error("%s", error)
        sys.exit(3)


def _save_patterns(config: SceneConfig, folder: Path) -> None:
    """Write one image per TV for every pattern to its own folder, the specs are in the file name."""
    for pattern in PATTERNS:
        try:
            pattern_config = config.with_pattern(pattern)
        except CalibrationError as error:
            log.warning("No %s: %s", pattern, error)
            continue
        (folder / pattern).mkdir(parents=True, exist_ok=True)
        for tv in config.tvs:
            path = folder / pattern / f"{tv_pattern_name(pattern_config, tv)}.png"
            cv2.imwrite(str(path), tv_pattern_image(pattern_config, tv))
            log.info("%s: %s", tv.name, path)


if __name__ == "__main__":
    main()
