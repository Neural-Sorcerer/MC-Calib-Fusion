"""
Configuration
=============

Reads the `configs/*.yml` files.
Relative paths in a config are relative to the folder of this config.
"""
from __future__ import annotations

# === Standard Libraries ===
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# === Local ===
from mc_calib.errors import CalibrationError
from mc_calib.files.yaml_file import read_yaml
from mc_calib.models.camera import FIXED, FREE


__all__ = ["BoardsConfig", "CalibrationConfig"]


@dataclass(frozen=True)
class BoardsConfig:
    """
    Layout of the ChArUco boards.

    The lists have one value per printed pattern. A pattern is the number of a board in the generated set,
    so the used boards can be any subset of it (`used_patterns`).
    """

    squares_x: list[int]        # number of squares in the X direction
    squares_y: list[int]        # number of squares in the Y direction
    square_size: list[float]    # real size of one square, its unit is the unit of all results
    length_square: float        # only the ratio length_marker / length_square matters
    length_marker: float
    used_patterns: list[int]    # patterns used for the calibration, board 0 is the first of them

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BoardsConfig:
        """
        Read the boards section of a config.

        Args:
            raw: Content of the config file

        Returns:
            Layout of the boards
        """
        used_patterns = raw.get("boards_index") or list(range(_required(raw, "number_board")))
        nb_patterns = max(used_patterns) + 1

        def per_pattern(list_key: str, single_key: str, default: float | None = None) -> list:
            """Use the list if the boards are different, otherwise repeat the single value."""
            values = raw.get(list_key) or [raw.get(single_key, default)] * nb_patterns
            if None in values:
                raise CalibrationError(f"\"{single_key}\" is missing in the config")
            if len(values) < nb_patterns:
                raise CalibrationError(f"\"{list_key}\" has {len(values)} values, but {nb_patterns} are needed")
            return values

        return cls(
            squares_x=per_pattern("number_x_square_per_board", "number_x_square"),
            squares_y=per_pattern("number_y_square_per_board", "number_y_square"),
            square_size=per_pattern("square_size_per_board", "square_size", default=1.0),
            length_square=_required(raw, "length_square"),
            length_marker=_required(raw, "length_marker"),
            used_patterns=used_patterns,
        )


@dataclass(frozen=True)
class CalibrationConfig:
    """All parameters of a calibration. The meaning of each one is written in `configs/*.yml`."""

    boards: BoardsConfig

    # Cameras
    camera_names: list[str]
    distortion_per_camera: list[int]
    cam_params_path: Path | None
    intrinsic_sigma_per_camera: list[float]  # -1: free, 0: fixed, > 0: pixels

    # Images
    root_path: Path
    keypoints_path: Path | None
    min_perc_pts: float
    refine_corner: bool

    # Optimization
    ransac_threshold: float
    number_iterations: int
    quaternion_averaging: bool
    he_approach: int

    # Output
    save_path: Path
    camera_params_file_name: str
    board_poses_file_name: str | None
    save_detection: bool
    save_reprojection: bool

    @classmethod
    def load(cls, config_path: Path | str) -> CalibrationConfig:
        """
        Read and check a config file.

        Args:
            config_path: Path to the YAML config

        Returns:
            Parameters of the calibration

        Raises:
            CalibrationError: If the file is missing or a parameter is wrong
        """
        config_path = Path(config_path)
        raw = read_yaml(config_path)

        camera_names = raw.get("camera_names") or []
        check_camera_names(camera_names)

        distortion_per_camera = raw.get("distortion_per_camera") or [raw.get("distortion_model", 0)] * len(camera_names)
        if len(distortion_per_camera) != len(camera_names):
            raise CalibrationError(
                f"\"distortion_per_camera\" has {len(distortion_per_camera)} values, "
                f"but \"camera_names\" has {len(camera_names)}"
            )
        if not set(distortion_per_camera) <= {0, 1}:
            raise CalibrationError("\"distortion_per_camera\" can be only 0 (Brown) or 1 (Kannala)")

        # Trust in the initial intrinsics. "fix_intrinsic" is the same for all cameras, the list is per camera
        is_fixed = bool(raw.get("fix_intrinsic", 0))
        default_sigma = FIXED if is_fixed else FREE
        intrinsic_sigma_per_camera = raw.get("intrinsic_sigma_per_camera") or [default_sigma] * len(camera_names)
        if is_fixed and raw.get("intrinsic_sigma_per_camera"):
            raise CalibrationError("Use either \"fix_intrinsic: 1\" or \"intrinsic_sigma_per_camera\", not both")
        if len(intrinsic_sigma_per_camera) != len(camera_names):
            raise CalibrationError(
                f"\"intrinsic_sigma_per_camera\" has {len(intrinsic_sigma_per_camera)} values, "
                f"but \"camera_names\" has {len(camera_names)}"
            )
        if not all(sigma == FREE or sigma >= FIXED for sigma in intrinsic_sigma_per_camera):
            raise CalibrationError(
                "\"intrinsic_sigma_per_camera\" can be only -1 (free), 0 (fixed) or a positive number of pixels"
            )

        def optional_path(key: str) -> Path | None:
            """Path relative to the config folder, or None for an empty value and "None"."""
            value = raw.get(key)
            return None if value in (None, "", "None") else config_path.parent / value

        root_path = optional_path("root_path")
        save_path = optional_path("save_path")
        if root_path is None or save_path is None:
            raise CalibrationError("\"root_path\" and \"save_path\" are required in the config")

        board_poses_file_name = raw.get("board_poses_file_name")
        return cls(
            boards=BoardsConfig.from_dict(raw),
            camera_names=camera_names,
            distortion_per_camera=distortion_per_camera,
            cam_params_path=optional_path("cam_params_path"),
            intrinsic_sigma_per_camera=[float(sigma) for sigma in intrinsic_sigma_per_camera],
            root_path=root_path,
            keypoints_path=optional_path("keypoints_path"),
            min_perc_pts=raw.get("min_perc_pts", 0.5),
            refine_corner=bool(raw.get("refine_corner", 1)),
            ransac_threshold=raw.get("ransac_threshold", 10),
            number_iterations=raw.get("number_iterations", 1000),
            quaternion_averaging=bool(raw.get("quaternion_averaging", 0)),
            he_approach=raw.get("he_approach", 0),
            save_path=save_path,
            camera_params_file_name=raw.get("camera_params_file_name") or "calibrated_cameras_data.yml",
            board_poses_file_name=None if board_poses_file_name in (None, "", "None") else board_poses_file_name,
            save_detection=bool(raw.get("save_detection", 0)),
            save_reprojection=bool(raw.get("save_reprojection", 0)),
        )


def check_camera_names(camera_names: list[str]) -> None:
    """
    Check that the camera names can be used as folder names and YAML keys.

    Args:
        camera_names: Names from the "camera_names" list of the config

    Raises:
        CalibrationError: If the list is empty, or a name is invalid or repeated
    """
    if not camera_names:
        raise CalibrationError(
            "\"camera_names\" is missing or empty in the config, for example: camera_names: [\"cam_0\", \"cam_1\"]"
        )
    for name in camera_names:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", str(name)):
            raise CalibrationError(
                f"Invalid camera name \"{name}\": use only latin letters, digits, '_' and '-', "
                "and start with a letter or '_'"
            )
        if camera_names.count(name) > 1:
            raise CalibrationError(f"Duplicate camera name \"{name}\"")


def _required(raw: dict[str, Any], key: str) -> Any:
    """Get a value that has no default."""
    if raw.get(key) is None:
        raise CalibrationError(f"\"{key}\" is missing in the config")
    return raw[key]
