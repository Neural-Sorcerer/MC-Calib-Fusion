"""
Scene Config
============

What is shown on the TVs, which markers are on the walls and how far a camera may be off.
"""
from __future__ import annotations

# === Standard Libraries ===
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

# === Third-Party Libraries ===
import cv2

# === Local ===
from mc_calib.errors import CalibrationError
from mc_calib.files.yaml_file import read_yaml


__all__ = ["APRILTAG", "CHARUCO", "CHECKERBOARD", "PATTERNS", "MarkerConfig", "SceneConfig", "TvConfig",
           "get_dictionary"]

# What the TVs show
CHARUCO = "charuco"             # each TV its own board, so it is known which TV is seen. Partly visible boards work
CHECKERBOARD = "checkerboard"   # the same board on all TVs, it must be visible as a whole
APRILTAG = "apriltag"           # a grid of AprilTags, each TV its own ids. Partly visible grids work
PATTERNS = (CHARUCO, CHECKERBOARD, APRILTAG)

SQUARE_PIXEL_TOLERANCE = 0.01   # width_mm / width_px and height_mm / height_px may differ by 1 %
X_ORDERS = ("increasing", "decreasing")


@dataclass(frozen=True)
class TvConfig:
    """One TV: its screen and which board it shows."""

    name: str
    note: str
    board: int          # 1, 2, 3...: which ChArUco or AprilTag board it shows, as --board of checker.py
    width_px: int
    height_px: int
    width_mm: float
    height_mm: float

    @property
    def mm_per_px(self) -> float:
        """Size of one screen pixel in mm."""
        return self.width_mm / self.width_px


@dataclass(frozen=True)
class MarkerConfig:
    """Markers printed on the walls with the same dictionary and size."""

    dictionary: str
    ids: tuple[int, ...]
    size_mm: float      # side of the black square
    place: str


@dataclass(frozen=True)
class SceneConfig:
    """Everything the scene tool needs to know."""

    calibration_path: Path
    images_path: Path | None      # images for `map`, one folder per camera
    save_path: Path             # folder of the scene files
    max_frames: int

    # TVs
    tv_pattern: str
    num_square_width: int
    num_square_height: int
    charuco_dictionary: str
    charuco_marker_ratio: float
    apriltag_dictionary: str
    tvs: tuple[TvConfig, ...]
    tv_x_order: str     # checkerboard: x of the first camera grows or falls along the list of TVs

    # Wall markers
    markers: tuple[MarkerConfig, ...]

    # Health check: the error a camera causes on a point at this distance
    at_distance_mm: float
    warn_mm: float
    fail_mm: float

    @property
    def tv_dictionary(self) -> str:
        """Dictionary of the markers on the TVs, empty for the checkerboard."""
        return {CHARUCO: self.charuco_dictionary, APRILTAG: self.apriltag_dictionary}.get(self.tv_pattern, "")

    @classmethod
    def load(cls, config_path: Path | str) -> SceneConfig:
        """
        Read and check a scene config.

        Args:
            config_path: Path to the YAML config

        Returns:
            The scene config

        Raises:
            CalibrationError: If the file is missing or a parameter is wrong
        """
        config_path = Path(config_path)
        raw = read_yaml(config_path)
        if "root_path" in raw:
            raise CalibrationError("\"root_path\" is now \"images_path\", rename it in the config")
        if not raw.get("calibration_path"):
            raise CalibrationError("\"calibration_path\" is required in the scene config")

        calibration_path = config_path.parent / raw["calibration_path"]
        config = cls(
            calibration_path=calibration_path,
            images_path=config_path.parent / raw["images_path"] if raw.get("images_path") else None,
            save_path=config_path.parent / raw["save_path"] if raw.get("save_path") else calibration_path.parent,
            max_frames=int(raw.get("max_frames", 8)),
            tv_pattern=raw.get("tv_pattern", CHARUCO),
            num_square_width=int(raw.get("num_square_width", 16)),
            num_square_height=int(raw.get("num_square_height", 9)),
            charuco_dictionary=raw.get("charuco_dictionary", "DICT_5X5_1000"),
            charuco_marker_ratio=float(raw.get("charuco_marker_ratio", 0.75)),
            apriltag_dictionary=raw.get("apriltag_dictionary", "DICT_APRILTAG_36h11"),
            tvs=tuple(_tv_from_dict(tv, i) for i, tv in enumerate(raw.get("tvs") or [])),
            tv_x_order=raw.get("tv_x_order", "increasing"),
            markers=tuple(_markers_from_dict(markers, i) for i, markers in enumerate(raw.get("markers") or [])),
            at_distance_mm=float(raw.get("at_distance_mm", 3000)),
            warn_mm=float(raw.get("warn_mm", 8)),
            fail_mm=float(raw.get("fail_mm", 12)),
        )
        config._check()
        return config

    def with_pattern(self, tv_pattern: str) -> SceneConfig:
        """Return the same config with another pattern on the TVs. Raises CalibrationError if it is not possible."""
        config = replace(self, tv_pattern=tv_pattern)
        config._check()
        return config

    def _check(self) -> None:
        """Raise CalibrationError if a parameter is wrong."""
        if self.tv_pattern not in PATTERNS:
            raise CalibrationError(f"\"tv_pattern\" must be one of {', '.join(PATTERNS)}, not \"{self.tv_pattern}\"")
        if not self.tvs and not self.markers:
            raise CalibrationError("The scene config has no \"tvs\" and no \"markers\": nothing to look for")
        if self.max_frames < 1 or min(self.num_square_width, self.num_square_height) < 3:
            raise CalibrationError("\"max_frames\" must be 1 or more, the boards need at least 3x3 squares")
        if not 0 < self.charuco_marker_ratio < 1:
            raise CalibrationError("\"charuco_marker_ratio\" must be between 0 and 1")
        if self.tv_x_order not in X_ORDERS:
            raise CalibrationError(f"\"tv_x_order\" must be one of {', '.join(X_ORDERS)}, not \"{self.tv_x_order}\"")
        if self.tv_pattern == CHECKERBOARD and (self.num_square_width + self.num_square_height) % 2 == 0:
            raise CalibrationError(
                "A checkerboard with an even (or odd) number of squares both ways looks the same rotated by 180 deg. "
                "Use one even and one odd number, for example 16 x 9"
            )
        if not 0 < self.warn_mm < self.fail_mm:
            raise CalibrationError("\"warn_mm\" must be positive and smaller than \"fail_mm\"")

        # --- TVs ---
        names = [tv.name for tv in self.tvs]
        if len(set(names)) != len(names) or len({tv.board for tv in self.tvs}) != len(self.tvs):
            raise CalibrationError("Two TVs have the same \"name\" or the same \"board\"")
        nb_ids = get_dictionary(self.tv_dictionary).bytesList.shape[0] if self.tv_dictionary else 0
        for tv in self.tvs:
            if abs(tv.width_mm / tv.width_px / (tv.height_mm / tv.height_px) - 1) > SQUARE_PIXEL_TOLERANCE:
                raise CalibrationError(f"{tv.name}: the screen pixels are not square, check width_mm and height_mm")
            if self.tv_dictionary and tv.board * self.nb_tv_ids_per_board > nb_ids:
                raise CalibrationError(
                    f"{tv.name}: board {tv.board} needs ids up to {tv.board * self.nb_tv_ids_per_board - 1}, "
                    f"{self.tv_dictionary} has only {nb_ids}"
                )

        # --- Wall markers ---
        seen = set()
        for markers in self.markers:
            nb_ids = get_dictionary(markers.dictionary).bytesList.shape[0]
            if markers.dictionary == self.tv_dictionary:
                raise CalibrationError(f"The wall markers can't use {markers.dictionary}, the TVs show it")
            if not markers.ids or not all(0 <= marker_id < nb_ids for marker_id in markers.ids):
                raise CalibrationError(f"Marker ids of {markers.dictionary} must be in 0..{nb_ids - 1}")
            if markers.size_mm <= 0:
                raise CalibrationError(f"\"size_mm\" of the markers \"{markers.place}\" must be positive")
            for marker_id in markers.ids:
                if (markers.dictionary, marker_id) in seen:
                    raise CalibrationError(f"Marker {marker_id} of {markers.dictionary} is listed twice")
                seen.add((markers.dictionary, marker_id))

    @property
    def nb_tv_ids_per_board(self) -> int:
        """Number of marker ids one TV board uses: ChArUco markers sit on half of the squares, AprilTags on all."""
        nb_squares = self.num_square_width * self.num_square_height
        return nb_squares // 2 if self.tv_pattern == CHARUCO else nb_squares


def get_dictionary(name: str) -> cv2.aruco.Dictionary:
    """
    Return an ArUco or AprilTag dictionary by its OpenCV name.

    Raises:
        CalibrationError: If OpenCV has no dictionary with this name
    """
    if not name.startswith("DICT_") or not hasattr(cv2.aruco, name):
        raise CalibrationError(f"Unknown marker dictionary \"{name}\", use an OpenCV name like DICT_APRILTAG_36h11")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def _tv_from_dict(raw: dict[str, Any], index: int) -> TvConfig:
    """Read one item of "tvs"."""
    keys = ("name", "board", "width_px", "height_px", "width_mm", "height_mm")
    missing = [key for key in keys if key not in raw]
    if missing:
        raise CalibrationError(f"Item {index} of \"tvs\" has no {', '.join(missing)}")
    tv = TvConfig(
        name=raw["name"], note=raw.get("note", ""), board=int(raw["board"]),
        width_px=int(raw["width_px"]), height_px=int(raw["height_px"]),
        width_mm=raw["width_mm"], height_mm=raw["height_mm"],
    )
    if tv.board < 1 or min(tv.width_px, tv.height_px, tv.width_mm, tv.height_mm) <= 0:
        raise CalibrationError(f"{tv.name}: \"board\" starts from 1, the sizes must be positive")
    return tv


def _markers_from_dict(raw: dict[str, Any], index: int) -> MarkerConfig:
    """Read one item of "markers"."""
    missing = [key for key in ("dictionary", "ids", "size_mm") if key not in raw]
    if missing:
        raise CalibrationError(f"Item {index} of \"markers\" has no {', '.join(missing)}")
    ids = raw["ids"] if isinstance(raw["ids"], list) else [raw["ids"]]
    return MarkerConfig(raw["dictionary"], tuple(int(i) for i in ids), raw["size_mm"], raw.get("place", ""))
