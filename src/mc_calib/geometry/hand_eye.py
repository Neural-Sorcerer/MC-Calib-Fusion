"""
Hand-Eye Calibration
====================

Finds the relative pose of two camera groups that never see the same object.

The trick: group 1 sees object 1 and group 2 sees object 2, and the objects are fixed to each other.
When the cameras move around them, both groups see the same motion from their own point of view.
Only one relative pose of the groups explains all these motions.
"""
from __future__ import annotations

# === Standard Libraries ===
import logging
from itertools import combinations

# === Third-Party Libraries ===
import cv2
import numpy as np

# === Local ===
from mc_calib.geometry.poses import average_poses, invert_pose, make_pose, rotation_angle_deg


__all__ = ["MIN_FRAMES", "calibrate_hand_eye", "calibrate_hand_eye_bootstrap"]

log = logging.getLogger(__name__)

MIN_FRAMES = 4                  # min number of frames where both groups see their objects
NB_CLUSTERS = 20                # frames are split into clusters of similar positions
NB_PICKED_CLUSTERS = 6          # one attempt uses one frame from each of these clusters
NB_ATTEMPTS = 200
MIN_GOOD_ATTEMPTS = 4
MAX_ROTATION_ERROR_DEG = 15     # attempts with a larger error are thrown away
OPENCV_SILENT = 0


def calibrate_hand_eye(
    group1_from_object1: list[np.ndarray],
    group2_from_object2: list[np.ndarray],
    method: int = cv2.CALIB_HAND_EYE_HORAUD,
) -> np.ndarray:
    """
    Find the relative pose of two groups from all given frames at once.

    Args:
        group1_from_object1: 4x4 pose of object 1 in group 1, one per frame
        group2_from_object2: 4x4 pose of object 2 in group 2 in the same frames
        method: OpenCV hand-eye method

    Returns:
        4x4 pose group1_from_group2
    """
    object1_from_group1 = [invert_pose(pose) for pose in group1_from_object1]
    rotation, translation = cv2.calibrateHandEye(
        [pose[:3, :3] for pose in object1_from_group1], [pose[:3, 3] for pose in object1_from_group1],
        [pose[:3, :3] for pose in group2_from_object2], [pose[:3, 3] for pose in group2_from_object2],
        method=method,
    )
    return make_pose(rotation, translation)


def calibrate_hand_eye_bootstrap(
    group1_from_object1: list[np.ndarray],
    group2_from_object2: list[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Find the relative pose of two groups from many small sets of frames and average the good results.

    It is more robust than one calibration from all frames: a few bad frames spoil only some of the attempts.

    Args:
        group1_from_object1: 4x4 pose of object 1 in group 1, one per frame
        group2_from_object2: 4x4 pose of object 2 in group 2 in the same frames
        rng: Random generator

    Returns:
        4x4 pose group1_from_group2
    """
    # --- Split the frames into clusters, to pick frames that are far from each other ---
    positions = np.array([
        np.concatenate([pose1[:3, 3], pose2[:3, 3]]) for pose1, pose2 in zip(group1_from_object1, group2_from_object2)
    ], dtype=np.float32)
    nb_clusters = min(NB_CLUSTERS, len(positions))
    cv2.setRNGSeed(0)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 10, 0.01)
    labels = cv2.kmeans(positions, nb_clusters, None, criteria, 5, cv2.KMEANS_PP_CENTERS)[1].ravel()
    clusters = [np.flatnonzero(labels == label) for label in np.unique(labels)]

    # --- Calibrate many times with different frames ---
    # Some attempts fail because the motion is too small. It is normal, so hide the errors of OpenCV
    log_level = cv2.getLogLevel()
    cv2.setLogLevel(OPENCV_SILENT)
    good_results = []
    for _ in range(NB_ATTEMPTS):
        picked = rng.choice(len(clusters), min(NB_PICKED_CLUSTERS, len(clusters)), replace=False)
        frames = [rng.choice(clusters[i]) for i in picked]
        poses1 = [group1_from_object1[i] for i in frames]
        poses2 = [group2_from_object2[i] for i in frames]
        group1_from_group2 = calibrate_hand_eye(poses1, poses2, cv2.CALIB_HAND_EYE_TSAI)
        if np.array_equal(group1_from_group2, np.eye(4)):
            continue  # OpenCV returns the identity when it fails
        if _max_rotation_error_deg(poses1, poses2, group1_from_group2) < MAX_ROTATION_ERROR_DEG:
            good_results.append(group1_from_group2)
    cv2.setLogLevel(log_level)

    if len(good_results) < MIN_GOOD_ATTEMPTS:
        log.warning("Bootstrap hand-eye failed, all frames are used at once. Check the result of this calibration")
        return calibrate_hand_eye(group1_from_object1, group2_from_object2)
    log.info("Hand-eye: %d of %d attempts are good", len(good_results), NB_ATTEMPTS)
    return average_poses(good_results, quaternion_averaging=True)


def _max_rotation_error_deg(
    poses1: list[np.ndarray], poses2: list[np.ndarray], group1_from_group2: np.ndarray,
) -> float:
    """Check that the objects are fixed to each other: object1_from_object2 must be the same in all frames."""
    rotations = [
        (invert_pose(pose1) @ group1_from_group2 @ pose2)[:3, :3] for pose1, pose2 in zip(poses1, poses2)
    ]
    return max(rotation_angle_deg(a.T @ b) for a, b in combinations(rotations, 2))
