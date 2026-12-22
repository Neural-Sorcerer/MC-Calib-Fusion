"""
Step 2: Calibrate Intrinsics
============================

Finds the focal length, principal point and distortion of each camera alone,
and the pose of each detected board in its camera.
"""
from __future__ import annotations

# === Standard Libraries ===
import logging

# === Third-Party Libraries ===
import cv2
import numpy as np

# === Local ===
from mc_calib.errors import CalibrationError
from mc_calib.files.results import load_intrinsics
from mc_calib.geometry.bundle_adjustment import BundleAdjustment
from mc_calib.geometry.pnp import estimate_pose
from mc_calib.models.board import BoardObservation
from mc_calib.models.calibration_data import CalibrationData
from mc_calib.models.camera import BROWN, FIXED, Camera


__all__ = ["calibrate_intrinsics"]

log = logging.getLogger(__name__)

# The first estimation by OpenCV is slow, so only some random boards are used
MAX_BOARDS_BROWN = 50
MAX_BOARDS_KANNALA = 500    # the fisheye model needs more boards, but it is faster
FISHEYE_BORDER = 0.05       # share of the image size, corners near the border make the fisheye estimation unstable


def calibrate_intrinsics(data: CalibrationData) -> None:
    """
    Fill the intrinsics of `data.cameras` and the board poses of `data.observations`.

    Boards without a pose are removed from `data.observations`.

    Args:
        data: Calibration data after step 1
    """
    if data.config.cam_params_path is not None:
        log.info("Loading initial intrinsics from %s", data.config.cam_params_path.resolve())
        load_intrinsics(data, data.config.cam_params_path)

    located_boards = []
    for camera in data.cameras.values():
        observations = [obs for obs in data.observations if obs.camera_id == camera.camera_id]
        if not observations:
            log.warning("%s doesn't see any board, it can't be calibrated", camera.name)
            continue

        if data.config.cam_params_path is None:
            try:
                _estimate_intrinsics(data, camera, observations)
            except cv2.error as error:
                raise CalibrationError(
                    f"{camera.name}: could not estimate the intrinsics from the images. Take more images where the "
                    f"board is tilted and not near the border, or set \"cam_params_path\". OpenCV says: {error}"
                ) from error
        observations = _estimate_board_poses(data, camera, observations)
        camera.initial_intrinsics = camera.intrinsics.copy()
        if camera.intrinsic_sigma != FIXED and observations:
            _refine_camera(data, camera, observations)

        log.info("%-10s fx %8.2f   fy %8.2f   cx %8.2f   cy %8.2f", camera.name, *camera.intrinsics[:4])
        located_boards += observations
    data.observations = located_boards


def _estimate_intrinsics(data: CalibrationData, camera: Camera, observations: list[BoardObservation]) -> None:
    """Get the first estimation of the intrinsics with OpenCV."""
    max_boards = MAX_BOARDS_BROWN if camera.distortion_model == BROWN else MAX_BOARDS_KANNALA
    if len(observations) > max_boards:
        observations = [observations[i] for i in data.rng.choice(len(observations), max_boards, replace=False)]

    if camera.distortion_model == BROWN:
        points_3d = [data.boards[obs.board_id].points_3d[obs.corner_ids].astype(np.float32) for obs in observations]
        points_2d = [obs.points_2d.astype(np.float32) for obs in observations]
        _, matrix, distortion, _, _ = cv2.calibrateCamera(points_3d, points_2d, camera.image_size, None, None)
    else:
        size = np.array(camera.image_size)
        observations = [
            obs for obs in observations
            if np.all((obs.points_2d > FISHEYE_BORDER * size) & (obs.points_2d < (1 - FISHEYE_BORDER) * size))
        ]
        points_3d = [data.boards[obs.board_id].points_3d[obs.corner_ids][None] for obs in observations]
        points_2d = [obs.points_2d[None] for obs in observations]
        flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
        _, matrix, distortion, _, _ = cv2.fisheye.calibrate(
            points_3d, points_2d, camera.image_size, np.eye(3), np.zeros(4), flags=flags
        )
    camera.set_intrinsics(matrix, distortion)


def _estimate_board_poses(
    data: CalibrationData, camera: Camera, observations: list[BoardObservation],
) -> list[BoardObservation]:
    """Find the pose of each board and remove wrong corners. Return only the boards with a pose."""
    located_boards = []
    for obs in observations:
        obs.camera_from_board, inliers = estimate_pose(
            data.boards[obs.board_id].points_3d[obs.corner_ids], obs.points_2d, camera,
            data.config.ransac_threshold, data.config.number_iterations, data.rng,
        )
        if obs.camera_from_board is not None:
            obs.points_2d, obs.corner_ids = obs.points_2d[inliers], obs.corner_ids[inliers]
            located_boards.append(obs)
    return located_boards


def _refine_camera(data: CalibrationData, camera: Camera, observations: list[BoardObservation]) -> None:
    """Refine the intrinsics of one camera together with the poses of all boards that it sees."""
    # Every board is alone here, so it is its own "object", and the camera is its own "group"
    board_poses = {obs.board_id: np.eye(4) for obs in observations}
    camera_from_board = {i: obs.camera_from_board for i, obs in enumerate(observations)}
    problem = BundleAdjustment(
        cameras=data.cameras,
        camera_poses={camera.camera_id: np.eye(4)},
        object_poses=camera_from_board,
        board_poses=board_poses,
        fixed_cameras={camera.camera_id},
        fixed_boards=set(board_poses),
        refine_intrinsics=True,
    )
    for i, obs in enumerate(observations):
        points_3d = data.boards[obs.board_id].points_3d[obs.corner_ids]
        problem.add_board_view(camera.camera_id, i, obs.board_id, points_3d, obs.points_2d)
    problem.solve(data.config.number_iterations)

    for i, obs in enumerate(observations):
        obs.camera_from_board = camera_from_board[i]
