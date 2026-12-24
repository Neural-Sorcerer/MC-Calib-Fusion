"""
Synthetic Dataset
=================

Simulates cameras and boards with known poses and writes the config and the detected corners.
The calibration must find the same poses.
"""
from __future__ import annotations

# === Standard Libraries ===
from pathlib import Path

# === Third-Party Libraries ===
import numpy as np

# === Local ===
from mc_calib.config import CalibrationConfig
from mc_calib.files.results import save_keypoints
from mc_calib.files.yaml_file import write_yaml
from mc_calib.geometry.poses import invert_pose, make_pose, transform_points
from mc_calib.models.board import BoardObservation
from mc_calib.models.calibration_data import CalibrationData


__all__ = ["make_config", "rotation_y", "simulate"]

IMAGE_SIZE = 1280, 960
INTRINSICS = {
    0: [900, 905, 640, 480, -0.1, 0.05, 0.001, -0.001, 0.0],    # Brown
    1: [500, 502, 645, 475, 0.05, -0.01, 0.002, -0.001, 0.0],   # Kannala
}


def rotation_y(degrees: float) -> np.ndarray:
    """Return a rotation around the vertical axis."""
    angle = np.radians(degrees)
    return np.array([
        [ np.cos(angle), 0, np.sin(angle)],
        [ 0,             1, 0            ],
        [-np.sin(angle), 0, np.cos(angle)],
    ])


def make_config(folder: Path, nb_cameras: int, nb_boards: int, **changes) -> Path:
    """Write a config with 6x6 boards. `changes` replace the default parameters."""
    (folder / "images").mkdir(parents=True, exist_ok=True)
    path = folder / "config.yml"
    write_yaml(path, {
        "number_x_square": 6, "number_y_square": 6, "number_board": nb_boards,
        "length_square": 0.04, "length_marker": 0.03, "square_size": 0.1,
        "camera_names": [f"cam_{i}" for i in range(nb_cameras)],
        "distortion_model": 0,
        "resolution_x": 600, "resolution_y": 600,
        "images_path": "images", "cam_params_path": "None", "fix_intrinsic": 0,
        "keypoints_path": "corners.yml",
        "min_perc_pts": 0.5, "refine_corner": 1,
        "ransac_threshold": 10, "number_iterations": 1000,
        "quaternion_averaging": 1, "he_approach": 0,
        "save_path": "results", "save_detection": 0, "save_reprojection": 0,
        **changes,
    })
    return path


def simulate(
    config_path: Path,
    camera_from_rig: list[np.ndarray],
    room_from_board: list[np.ndarray],
    nb_frames: int = 40,
    noise: float = 0.05,
) -> None:
    """
    Move the cameras around the boards and write all visible corners to `keypoints_path` of the config.

    Args:
        config_path: Config written by `make_config`
        camera_from_rig: 4x4 pose of each camera in the moving rig
        room_from_board: 4x4 pose of each board in the room
        nb_frames: Number of rig positions
        noise: Standard deviation of the corner noise in pixels
    """
    rng = np.random.default_rng(1)
    data = CalibrationData.from_config(CalibrationConfig.load(config_path))
    for camera in data.cameras.values():
        camera.image_size = IMAGE_SIZE
        camera.intrinsics = np.array(INTRINSICS[camera.distortion_model], dtype=float)

    for frame_id in range(nb_frames):
        rig_from_room = invert_pose(make_pose(rng.uniform(-0.4, 0.4, 3), rng.uniform(-0.25, 0.25, 3)))
        for camera in data.cameras.values():
            for board in data.boards.values():
                camera_from_board = (
                    camera_from_rig[camera.camera_id] @ rig_from_room @ room_from_board[board.board_id]
                )
                points = transform_points(camera_from_board, board.points_3d)
                if camera_from_board[2, 2] < 0.2 or np.any(points[:, 2] < 0.1):
                    continue  # the camera sees the back of the board, or the board is behind the camera

                pixels = camera.project(points)
                visible = np.flatnonzero(np.all((pixels > 0) & (pixels < IMAGE_SIZE), axis=1))
                if len(visible) > len(points) / 2:
                    data.observations.append(BoardObservation(
                        camera.camera_id, frame_id, board.board_id,
                        pixels[visible] + rng.normal(0, noise, (len(visible), 2)), visible,
                        Path(f"{frame_id:04d}.png"),
                    ))
    save_keypoints(data, data.config.keypoints_path)
