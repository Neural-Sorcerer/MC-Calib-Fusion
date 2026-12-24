"""
Step 1: Detect Boards
=====================

Finds the ChArUco boards in all images, or loads corners that were detected before.
"""
from __future__ import annotations

# === Standard Libraries ===
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# === Third-Party Libraries ===
import cv2
import numpy as np

# === Local ===
from mc_calib.errors import CalibrationError
from mc_calib.files.image_files import NB_THREADS, match_frames_by_name
from mc_calib.files.results import load_keypoints
from mc_calib.geometry.corner_refinement import refine_corners
from mc_calib.models.board import DICTIONARY, Board, BoardObservation
from mc_calib.models.calibration_data import CalibrationData


__all__ = ["detect_boards"]

log = logging.getLogger(__name__)

MIN_CORNERS = 5             # boards with fewer detected corners are skipped
OPENCV_CORNER_SHIFT = 0.5   # pixels, OpenCV returns ChArUco corners with this shift (fixed in OpenCV 4.14)
MIN_LINE_DISTANCE = 0.1     # in squares, corners closer to one line than this can't give a pose


def detect_boards(data: CalibrationData) -> None:
    """
    Fill `data.observations` and the image sizes of `data.cameras`.

    Args:
        data: Calibration data with boards and cameras

    Raises:
        CalibrationError: If no board is found
    """
    keypoints_path = data.config.keypoints_path
    if keypoints_path is not None and keypoints_path.is_file():
        log.info("Loading detected corners from %s", keypoints_path.resolve())
        load_keypoints(data, keypoints_path)
    else:
        _detect_in_images(data)

    if not data.observations:
        raise CalibrationError("No boards detected by any camera")


def _detect_in_images(data: CalibrationData) -> None:
    """Detect the boards in the images of all cameras."""
    camera_dirs = [data.config.images_path / camera.name for camera in data.cameras.values()]
    width = max(len(camera.name) for camera in data.cameras.values())
    for camera, frames in zip(data.cameras.values(), match_frames_by_name(camera_dirs)):
        first_image = _read_image(next(iter(frames.values())))
        camera.image_size = first_image.shape[1], first_image.shape[0]

        # Several images at the same time. The result has the same order as the images
        with ThreadPoolExecutor(NB_THREADS) as pool:
            results = pool.map(lambda frame: _detect_in_image(data, camera.camera_id, *frame), frames.items())
            observations = [observation for image_result in results for observation in image_result]
        data.observations += observations
        log.info("%-*s  %3d boards in %d images", width, camera.name, len(observations), len(frames))


def _detect_in_image(data: CalibrationData, camera_id: int, frame_id: int, path: Path) -> list[BoardObservation]:
    """Detect all boards in one image."""
    image = _read_image(path)
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # --- Find the markers, they are common for all boards ---
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshConstant = 1
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICTIONARY), params)
    marker_corners, marker_ids, _ = detector.detectMarkers(image)
    if marker_ids is None:
        return []

    observations = []
    for board in data.boards.values():
        # --- Find the corners between the markers of this board ---
        corners, corner_ids, _, _ = cv2.aruco.CharucoDetector(board.charuco).detectBoard(
            image, markerCorners=marker_corners, markerIds=marker_ids
        )
        if corners is None:
            continue
        corners, corner_ids = corners.reshape(-1, 2) - OPENCV_CORNER_SHIFT, corner_ids.ravel()

        # --- Keep the board only if enough of it is visible ---
        min_corners = int(data.config.min_perc_pts * len(board.points_3d) + 0.5) + 1
        if len(corners) < min_corners:
            continue

        # --- Make the corners more precise. Bad corners are removed, even a few of them spoil the calibration ---
        if data.config.refine_corner:
            corners, is_refined = refine_corners(gray_image, corners)
            corners, corner_ids = corners[is_refined], corner_ids[is_refined]
        if len(corners) < MIN_CORNERS or _is_one_line(board, corner_ids):
            continue

        observations.append(
            BoardObservation(camera_id, frame_id, board.board_id, corners.astype(float), corner_ids, path)
        )
    return observations


def _is_one_line(board: Board, corner_ids: np.ndarray) -> bool:
    """Check if all visible corners are on one line of the board."""
    points = board.points_3d[corner_ids, :2]
    centered = points - points.mean(axis=0)
    line_normal = np.linalg.svd(centered, full_matrices=False)[2][1]
    return np.mean(np.abs(centered @ line_normal)) <= MIN_LINE_DISTANCE * board.square_size


def _read_image(path: Path) -> np.ndarray:
    """Read a color image."""
    image = cv2.imread(str(path))
    if image is None:
        raise CalibrationError(f"Could not read the image {path}")
    return image
