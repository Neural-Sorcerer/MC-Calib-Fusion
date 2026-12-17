"""
Projection
==========

Camera models: how a 3D point becomes a pixel, with the derivatives for the optimization.
The formulas are the same as in OpenCV (`cv2.projectPoints` and `cv2.fisheye.projectPoints`).
"""
from __future__ import annotations

# === Third-Party Libraries ===
import numpy as np


__all__ = ["project_points"]


def project_points(
    points: np.ndarray,
    intrinsics: np.ndarray,
    is_fisheye: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Project 3D points to the images. Each point can belong to a different camera.

    Args:
        points: (N, 3) points in the coordinates of their cameras
        intrinsics: (N, 9) fx, fy, cx, cy and 5 distortion parameters of the camera of each point
        is_fisheye: (N,) True for the Kannala model, False for the Brown model

    Returns:
        pixels (N, 2), their derivatives by the points (N, 2, 3) and by the intrinsics (N, 2, 9)
    """
    # --- Point on the plane z = 1 ---
    x = points[:, 0] / points[:, 2]
    y = points[:, 1] / points[:, 2]
    d_xy_d_point = np.zeros((len(points), 2, 3))
    d_xy_d_point[:, 0, 0] = d_xy_d_point[:, 1, 1] = 1 / points[:, 2]
    d_xy_d_point[:, 0, 2] = -x / points[:, 2]
    d_xy_d_point[:, 1, 2] = -y / points[:, 2]

    # --- Distortion ---
    distorted = np.empty((len(points), 2))
    d_distorted_d_xy = np.empty((len(points), 2, 2))
    d_distorted_d_params = np.zeros((len(points), 2, 5))
    for mask, distort in ((~is_fisheye, _distort_brown), (is_fisheye, _distort_kannala)):
        if mask.any():
            distorted[mask], d_distorted_d_xy[mask], d_distorted_d_params[mask] = distort(
                x[mask], y[mask], intrinsics[mask, 4:]
            )

    # --- Pixels ---
    focal, center = intrinsics[:, 0:2], intrinsics[:, 2:4]
    pixels = focal * distorted + center
    d_pixel_d_point = focal[:, :, None] * (d_distorted_d_xy @ d_xy_d_point)
    d_pixel_d_intrinsics = np.zeros((len(points), 2, 9))
    d_pixel_d_intrinsics[:, 0, 0] = distorted[:, 0]  # fx
    d_pixel_d_intrinsics[:, 1, 1] = distorted[:, 1]  # fy
    d_pixel_d_intrinsics[:, 0, 2] = 1                # cx
    d_pixel_d_intrinsics[:, 1, 3] = 1                # cy
    d_pixel_d_intrinsics[:, :, 4:] = focal[:, :, None] * d_distorted_d_params
    return pixels, d_pixel_d_point, d_pixel_d_intrinsics


def _distort_brown(x: np.ndarray, y: np.ndarray, params: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Distortion of a perspective camera (Brown model).

    Args:
        x: (N,) points on the plane z = 1
        y: (N,) points on the plane z = 1
        params: (N, 5) k1, k2, p1, p2, k3

    Returns:
        distorted points (N, 2), their derivatives by x, y (N, 2, 2) and by the parameters (N, 2, 5)
    """
    k1, k2, p1, p2, k3 = params.T
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    d_radial = 2 * (k1 + r2 * (2 * k2 + r2 * 3 * k3))  # derivative by r2, multiplied by 2

    distorted = np.stack([
        x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
        y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y,
    ], axis=1)

    by_xy = np.empty((len(x), 2, 2))
    by_xy[:, 0, 0] = radial + x * x * d_radial + 2 * p1 * y + 6 * p2 * x
    by_xy[:, 1, 1] = radial + y * y * d_radial + 6 * p1 * y + 2 * p2 * x
    by_xy[:, 0, 1] = by_xy[:, 1, 0] = x * y * d_radial + 2 * p1 * x + 2 * p2 * y

    by_params = np.stack([
        np.stack([x * r2, x * r2**2, 2 * x * y, r2 + 2 * x * x, x * r2**3], axis=1),
        np.stack([y * r2, y * r2**2, r2 + 2 * y * y, 2 * x * y, y * r2**3], axis=1),
    ], axis=1)
    return distorted, by_xy, by_params


def _distort_kannala(x: np.ndarray, y: np.ndarray, params: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Distortion of a fisheye camera (Kannala model).

    Args:
        x: (N,) points on the plane z = 1
        y: (N,) points on the plane z = 1
        params: (N, 5) k1, k2, k3, k4 and one unused value

    Returns:
        distorted points (N, 2), their derivatives by x, y (N, 2, 2) and by the parameters (N, 2, 5)
    """
    k1, k2, k3, k4, _ = params.T
    r = np.maximum(np.hypot(x, y), 1e-8)  # not zero, because we divide by it
    theta = np.arctan(r)
    t2 = theta * theta
    theta_d = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
    scale = theta_d / r
    distorted = np.stack([x * scale, y * scale], axis=1)

    # Derivative of the scale by r, divided by r
    d_theta_d = (1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))) / (1 + r * r)
    d_scale = (d_theta_d - scale) / (r * r)

    by_xy = np.empty((len(x), 2, 2))
    by_xy[:, 0, 0] = scale + x * x * d_scale
    by_xy[:, 1, 1] = scale + y * y * d_scale
    by_xy[:, 0, 1] = by_xy[:, 1, 0] = x * y * d_scale

    direction = np.stack([x / r, y / r], axis=1)
    powers = np.stack([theta**3, theta**5, theta**7, theta**9, np.zeros_like(theta)], axis=1)
    by_params = direction[:, :, None] * powers[:, None, :]
    return distorted, by_xy, by_params
