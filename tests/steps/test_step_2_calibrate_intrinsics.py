"""Tests of the intrinsic calibration."""
from __future__ import annotations

# === Standard Libraries ===
from pathlib import Path

# === Third-Party Libraries ===
import cv2
import numpy as np

# === Local ===
from mc_calib.config import CalibrationConfig
from mc_calib.geometry.poses import make_pose, transform_points
from mc_calib.models.board import BoardObservation
from mc_calib.models.calibration_data import CalibrationData
from mc_calib.steps.step_2_calibrate_intrinsics import calibrate_intrinsics
from tests.synthetic import make_config


# 190 deg fisheye (SH3): with its default start cv2.fisheye.calibrate fails with "fabs(norm_u1) > 0"
WIDE_FISHEYE = [515.0, 515.0, 960.0, 768.0, 0.095, -0.007, -0.012, 0.0025, 0.0]
WIDE_FISHEYE_SIZE = 1920, 1536


def test_wide_fisheye_without_initial_intrinsics(tmp_path: Path) -> None:
    """The intrinsics of a 190 deg fisheye are found from the images alone."""
    data = CalibrationData.from_config(CalibrationConfig.load(make_config(
        tmp_path, nb_cameras=1, nb_boards=1, distortion_model=1, number_x_square=7, number_y_square=7,
    )))
    camera, board = data.cameras[0], data.boards[0]
    camera.image_size = WIDE_FISHEYE_SIZE
    camera.intrinsics = np.array(WIDE_FISHEYE)

    # Boards in all directions up to 80 deg off-axis, roughly turned to the camera
    rng = np.random.default_rng(0)
    for frame_id in range(300):
        theta, phi, distance = np.radians(rng.uniform(0, 80)), rng.uniform(0, 2 * np.pi), rng.uniform(0.6, 1.5)
        direction = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
        x_axis = np.cross([0, 1, 0], -direction)
        x_axis /= np.linalg.norm(x_axis)
        rotation = np.stack([x_axis, np.cross(-direction, x_axis), -direction], axis=1)
        rotation = rotation @ cv2.Rodrigues(rng.uniform(-0.5, 0.5, 3))[0]
        camera_from_board = make_pose(rotation, distance * direction - rotation @ board.points_3d.mean(axis=0))

        points = transform_points(camera_from_board, board.points_3d)
        if np.any(points[:, 2] < 0.05):
            continue
        pixels = camera.project(points)
        visible = np.flatnonzero(np.all((pixels > 0) & (pixels < WIDE_FISHEYE_SIZE), axis=1))
        if len(visible) > len(points) / 2:
            data.observations.append(BoardObservation(
                0, frame_id, 0, pixels[visible] + rng.normal(0, 0.1, (len(visible), 2)), visible, Path("image.png"),
            ))

    camera.intrinsics[:] = 0
    calibrate_intrinsics(data)

    np.testing.assert_allclose(camera.intrinsics[:4], WIDE_FISHEYE[:4], atol=1.0)
    np.testing.assert_allclose(camera.intrinsics[4:8], WIDE_FISHEYE[4:8], atol=0.005)
