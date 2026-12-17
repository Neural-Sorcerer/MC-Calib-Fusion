"""
Result Images
=============

Draws detected and projected corners on the images, to check the calibration by eye.
"""
from __future__ import annotations

# === Standard Libraries ===
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# === Third-Party Libraries ===
import cv2
import numpy as np

# === Local ===
from mc_calib.files.image_files import NB_THREADS
from mc_calib.models.calibration_data import CalibrationData


__all__ = ["save_detection_images", "save_reprojection_images"]

# Colors are BGR
GREEN = (0, 255, 0)
RED = (0, 0, 255)
BOARD_COLORS = [(0, 200, 0), (255, 100, 0), (0, 140, 255), (200, 0, 200), (0, 220, 220), (220, 220, 0)]


def save_detection_images(data: CalibrationData, folder: Path) -> None:
    """Save images with the detected corners, each board has its own color."""
    points = defaultdict(list)
    for obs in data.observations:
        points[obs.camera_id, obs.image_path].append((obs.points_2d, BOARD_COLORS[obs.board_id % len(BOARD_COLORS)]))
    _draw_and_save(data, folder, points)


def save_reprojection_images(data: CalibrationData, folder: Path) -> None:
    """Save images with the projected corners (red) under the detected ones (green)."""
    points = defaultdict(list)
    for group in data.groups.values():
        for obs in data.observations:
            projected = data.project_observation(group, obs) if obs.camera_id in group.camera_poses else None
            if projected is not None:
                points[obs.camera_id, obs.image_path] += [(projected, RED), (obs.points_2d, GREEN)]
    _draw_and_save(data, folder, points)


def _draw_and_save(
    data: CalibrationData,
    folder: Path,
    points: dict[tuple[int, Path], list[tuple[np.ndarray, tuple[int, int, int]]]],
) -> None:
    """Draw colored points: (camera id, image path) -> [(pixels, color), ...]."""
    for camera in data.cameras.values():
        (folder / camera.name).mkdir(parents=True, exist_ok=True)

    def draw_one(item: tuple) -> None:
        """Draw and save one image."""
        (camera_id, image_path), layers = item
        image = cv2.imread(str(image_path))
        if image is None:
            return  # the corners were loaded from a file and the images are not available
        radius = max(2, image.shape[1] // 480)
        for pixels, color in layers:
            for x, y in pixels.astype(int).tolist():
                cv2.circle(image, (x, y), radius, color, cv2.FILLED)
        cv2.imwrite(str(folder / data.cameras[camera_id].name / f"{image_path.stem}.jpg"), image)

    with ThreadPoolExecutor(NB_THREADS) as pool:
        list(pool.map(draw_one, points.items()))
