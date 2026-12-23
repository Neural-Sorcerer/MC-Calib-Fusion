"""
Calibrated Rig
==============

The cameras of a calibrated_cameras_data.yml: intrinsics and poses in the frame of the first camera (mm).
"""
from __future__ import annotations

# === Standard Libraries ===
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# === Third-Party Libraries ===
import cv2
import numpy as np

# === Local ===
from mc_calib.errors import CalibrationError
from mc_calib.files.yaml_file import read_yaml
from mc_calib.geometry.poses import invert_pose, transform_points
from mc_calib.models.camera import KANNALA, Camera


__all__ = ["RigCamera", "load_rig"]

MIN_DEPTH = 1.0     # mm, points closer to the camera plane or behind it are not projected
UNDISTORT_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)


@dataclass(frozen=True)
class RigCamera:
    """A calibrated camera and where it is."""

    camera: Camera
    ref_from_camera: np.ndarray     # 4x4, ref = frame of the calibration file (the first camera)

    @property
    def name(self) -> str:
        """Name of the camera, also its image folder."""
        return self.camera.name

    @property
    def camera_from_ref(self) -> np.ndarray:
        """4x4 pose that moves points from the reference frame to this camera."""
        return invert_pose(self.ref_from_camera)

    @property
    def center(self) -> np.ndarray:
        """Position of the camera in the reference frame."""
        return self.ref_from_camera[:3, 3]

    def project(self, points_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Project points of the reference frame.

        Args:
            points_ref: (N, 3) points

        Returns:
            pixels (N, 2) and which of them are in front of the camera (N,)
        """
        points = transform_points(self.camera_from_ref, points_ref)
        is_front = points[:, 2] > MIN_DEPTH
        pixels = np.full((len(points), 2), np.nan)
        if is_front.any():
            pixels[is_front] = self.camera.project(points[is_front])
        return pixels, is_front

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        """
        Return the viewing directions of pixels.

        Args:
            pixels: (N, 2) pixels

        Returns:
            (N, 3) unit vectors in the camera coordinates
        """
        normalized = undistort(self.camera, pixels)
        rays = np.column_stack([normalized, np.ones(len(normalized))])
        return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def undistort(camera: Camera, pixels: np.ndarray) -> np.ndarray:
    """Return the (N, 2) points on the plane z = 1 that the camera sees at these pixels."""
    pixels = np.asarray(pixels, dtype=float).reshape(-1, 1, 2)
    if camera.distortion_model == KANNALA:
        return cv2.fisheye.undistortPoints(
            pixels, camera.camera_matrix, camera.distortion, criteria=UNDISTORT_CRITERIA,
        )[:, 0]
    matrix, distortion = camera.camera_matrix, camera.distortion
    return cv2.undistortPointsIter(pixels, matrix, distortion, None, None, UNDISTORT_CRITERIA)[:, 0]


def load_rig(path: Path) -> tuple[dict[str, RigCamera], dict[str, Any]]:
    """
    Read the cameras of a calibration result.

    Args:
        path: calibrated_cameras_data.yml written by the calibration

    Returns:
        The cameras by name, and the whole content of the file (it is copied to the scene files)

    Raises:
        CalibrationError: If the file is missing or has no camera
    """
    content = read_yaml(path)
    cameras = {}
    for name, node in content.items():
        if not isinstance(node, dict) or "camera_matrix" not in node:
            continue
        camera = Camera(len(cameras), name, int(node.get("distortion_type", 0)))
        camera.set_intrinsics(node["camera_matrix"], node["distortion_vector"])
        camera.image_size = int(node["img_width"]), int(node["img_height"])
        cameras[name] = RigCamera(camera, np.asarray(node["camera_pose_matrix"], dtype=float))
    if not cameras:
        raise CalibrationError(f"No camera in {path}")
    return cameras, content
