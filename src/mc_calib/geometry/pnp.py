"""
Pose Estimation (PnP)
=====================

Finds where a board or an object is, from its corners in one image.
RANSAC is used to ignore corners that were detected in a wrong place.
"""
from __future__ import annotations

# === Third-Party Libraries ===
import cv2
import numpy as np

# === Local ===
from mc_calib.geometry.poses import make_pose
from mc_calib.models.camera import KANNALA, Camera


__all__ = ["MIN_POINTS", "estimate_pose"]

MIN_POINTS = 4      # P3P needs 3 points + 1 point to choose between its solutions
CONFIDENCE = 0.99   # wanted probability that RANSAC tries at least one sample without wrong corners


def estimate_pose(
    points_3d: np.ndarray,
    points_2d: np.ndarray,
    camera: Camera,
    threshold: float,
    max_iterations: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray | None, np.ndarray]:
    """
    Estimate the pose of known 3D points from one image.

    Args:
        points_3d: (N, 3) points in the coordinates of the board or object
        points_2d: (N, 2) detected pixels
        camera: Camera with known intrinsics
        threshold: Max distance in pixels between a correct corner and its projection
        max_iterations: Max number of RANSAC iterations
        rng: Random generator

    Returns:
        4x4 pose camera_from_points (None if not found) and the indexes of the correct corners
    """
    nothing_found = None, np.empty(0, dtype=int)
    if len(points_3d) < MIN_POINTS:
        return nothing_found

    # OpenCV PnP doesn't know the fisheye model, so remove this distortion first
    matrix, distortion = camera.camera_matrix, camera.distortion
    if camera.distortion_model == KANNALA:
        points_2d = cv2.fisheye.undistortPoints(points_2d[:, None], matrix, distortion, P=matrix)[:, 0]
        distortion = None

    # --- RANSAC: try random samples and keep the pose that fits the most corners ---
    best_inliers = nothing_found[1]
    best_pose = None
    nb_needed, nb_tries = max_iterations, 0
    for _ in range(max_iterations):
        if nb_tries >= nb_needed:
            break
        nb_tries += 1

        sample = rng.choice(len(points_3d), MIN_POINTS, replace=False)
        is_found, rvec, tvec = cv2.solvePnP(
            points_3d[sample], points_2d[sample], matrix, distortion, flags=cv2.SOLVEPNP_P3P
        )
        if not is_found:
            continue

        projected = cv2.projectPoints(points_3d, rvec, tvec, matrix, distortion)[0][:, 0]
        inliers = np.flatnonzero(np.linalg.norm(projected - points_2d, axis=1) < threshold)
        if len(inliers) > len(best_inliers):
            best_inliers, best_pose = inliers, (rvec, tvec)
            # The more corners fit, the fewer tries are needed
            bad_sample_probability = np.clip(1 - (len(inliers) / len(points_3d)) ** 3, 1e-5, 1 - 1e-5)
            nb_needed = round(np.log(1 - CONFIDENCE) / np.log(bad_sample_probability))
            nb_tries = 0

    if len(best_inliers) < MIN_POINTS:
        return nothing_found

    # --- Refine the best pose with all correct corners ---
    _, rvec, tvec = cv2.solvePnP(
        points_3d[best_inliers], points_2d[best_inliers], matrix, distortion,
        *best_pose, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
    )
    return make_pose(rvec, tvec), best_inliers
