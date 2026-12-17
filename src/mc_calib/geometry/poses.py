"""
Poses
=====

A pose is a 4x4 matrix that moves points from one coordinate system to another.
The name of a pose says which ones, so a chain of poses reads like dominoes:

    camera_from_board = camera_from_object @ object_from_board
    board_from_camera = invert_pose(camera_from_board)
"""
from __future__ import annotations

# === Third-Party Libraries ===
import cv2
import numpy as np


__all__ = [
    "average_poses",
    "invert_pose",
    "make_pose",
    "pose_to_vector",
    "rotation_angle_deg",
    "transform_points",
]


def make_pose(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """
    Build a 4x4 pose.

    Args:
        rotation: 3x3 rotation matrix or Rodrigues rotation vector
        translation: Translation vector

    Returns:
        4x4 pose
    """
    pose = np.eye(4)
    pose[:3, :3] = rotation if np.shape(rotation) == (3, 3) else cv2.Rodrigues(np.asarray(rotation, dtype=float))[0]
    pose[:3, 3] = np.ravel(translation)
    return pose


def pose_to_vector(pose: np.ndarray) -> np.ndarray:
    """
    Convert a 4x4 pose to 6 numbers.

    Args:
        pose: 4x4 pose

    Returns:
        Rodrigues rotation vector (3 values) and translation (3 values)
    """
    return np.concatenate([cv2.Rodrigues(pose[:3, :3])[0].ravel(), pose[:3, 3]])


def invert_pose(pose: np.ndarray) -> np.ndarray:
    """Return the inverse pose: a_from_b -> b_from_a."""
    inverse = np.eye(4)
    inverse[:3, :3] = pose[:3, :3].T
    inverse[:3, 3] = -pose[:3, :3].T @ pose[:3, 3]
    return inverse


def transform_points(pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Move (N, 3) points with a 4x4 pose."""
    return points @ pose[:3, :3].T + pose[:3, 3]


def rotation_angle_deg(rotation: np.ndarray) -> float:
    """Return the angle of a 3x3 rotation matrix in degrees."""
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))


def average_poses(poses: list[np.ndarray], quaternion_averaging: bool) -> np.ndarray:
    """
    Average several measurements of the same pose.

    Args:
        poses: 4x4 poses
        quaternion_averaging: False: median rotation (robust to bad measurements), True: mean rotation

    Returns:
        4x4 average pose, the translation is always the median
    """
    translation = np.median([pose[:3, 3] for pose in poses], axis=0)

    if quaternion_averaging:
        # The rotation closest to the sum of the matrices. It is the same rotation as the quaternion average
        # of Markley et al. (https://ntrs.nasa.gov/citations/20070017872), but without quaternions
        u, _, vt = np.linalg.svd(np.sum([pose[:3, :3] for pose in poses], axis=0))
        return make_pose(u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt, translation)

    # Near 180 degrees, two very close rotations can have opposite vectors: v and v - 2*pi*v/|v|.
    # Take the version that is closer to the first vector, otherwise the median makes no sense
    vectors = np.array([pose_to_vector(pose)[:3] for pose in poses])
    angles = np.linalg.norm(vectors, axis=1, keepdims=True)
    opposite = vectors * (1 - 2 * np.pi / np.maximum(angles, 1e-12))
    is_closer = np.linalg.norm(opposite - vectors[0], axis=1) < np.linalg.norm(vectors - vectors[0], axis=1)
    vectors[is_closer] = opposite[is_closer]
    return make_pose(np.median(vectors, axis=0), translation)
