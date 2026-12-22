"""
Camera
======

Intrinsic parameters of one camera.
"""
from __future__ import annotations

# === Third-Party Libraries ===
import numpy as np

# === Local ===
from mc_calib.geometry.projection import project_points


__all__ = ["BROWN", "FIXED", "FREE", "KANNALA", "Camera"]

# Distortion models, the numbers are used in the config and in the result files
BROWN = 0       # perspective camera, 5 parameters: k1, k2, p1, p2, k3
KANNALA = 1     # fisheye camera, 4 parameters: k1, k2, k3, k4

# Special values of "intrinsic_sigma_per_camera" in the config, any positive value is a sigma in pixels
FREE = -1       # the intrinsics are refined without limits
FIXED = 0       # the intrinsics are not refined


class Camera:
    """One camera: its name, image size, focal length, principal point and distortion."""

    def __init__(self, camera_id: int, name: str, distortion_model: int, intrinsic_sigma: float = FREE) -> None:
        """
        Initialize a camera with unknown intrinsics.

        Args:
            camera_id: Index of the camera, the order is the same as in the config
            name: Name of the image folder, also used in the result files
            distortion_model: BROWN or KANNALA
            intrinsic_sigma: Trust in the initial intrinsics: FREE, FIXED or how many pixels they may be wrong
        """
        self.camera_id = camera_id
        self.name = name
        self.distortion_model = distortion_model
        self.image_size = (0, 0)  # width, height

        # fx, fy, cx, cy + distortion (the last value is not used by KANNALA)
        self.intrinsics = np.zeros(9)

        # The refinement keeps the intrinsics near the initial ones, the closer the smaller the sigma
        self.intrinsic_sigma = intrinsic_sigma
        self.initial_intrinsics: np.ndarray | None = None  # saved just before the first refinement

    @property
    def nb_distortion(self) -> int:
        """Number of distortion parameters of the model."""
        return 5 if self.distortion_model == BROWN else 4

    @property
    def camera_matrix(self) -> np.ndarray:
        """3x3 camera matrix K."""
        fx, fy, cx, cy = self.intrinsics[:4]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])

    @property
    def distortion(self) -> np.ndarray:
        """Distortion parameters in the OpenCV order."""
        return self.intrinsics[4:4 + self.nb_distortion]

    def set_intrinsics(self, camera_matrix: np.ndarray, distortion: np.ndarray) -> None:
        """
        Set the intrinsics.

        Args:
            camera_matrix: 3x3 camera matrix K
            distortion: Distortion parameters in the OpenCV order
        """
        self.intrinsics[:4] = camera_matrix[0, 0], camera_matrix[1, 1], camera_matrix[0, 2], camera_matrix[1, 2]
        self.intrinsics[4:4 + self.nb_distortion] = np.ravel(distortion)[:self.nb_distortion]

    def project(self, points_3d: np.ndarray) -> np.ndarray:
        """
        Project 3D points to the image.

        Args:
            points_3d: (N, 3) points in the camera coordinates

        Returns:
            (N, 2) pixels
        """
        is_fisheye = np.full(len(points_3d), self.distortion_model == KANNALA)
        return project_points(points_3d, np.tile(self.intrinsics, (len(points_3d), 1)), is_fisheye)[0]
