"""
Object Poses
============

Finds where the 3D objects are in each frame. Used by several steps.
"""
from __future__ import annotations

# === Standard Libraries ===
from collections import defaultdict

# === Third-Party Libraries ===
import numpy as np

# === Local ===
from mc_calib.geometry.pnp import estimate_pose
from mc_calib.geometry.poses import average_poses, invert_pose, transform_points
from mc_calib.models.calibration_data import CalibrationData


__all__ = ["locate_objects_in_cameras", "locate_objects_in_groups"]


def locate_objects_in_cameras(data: CalibrationData) -> dict[tuple[int, int, int], np.ndarray]:
    """
    Estimate the pose of each object in each image.

    Args:
        data: Calibration data with objects

    Returns:
        (camera id, frame id, object id) -> 4x4 pose camera_from_object
    """
    # Corners of all visible boards of the object, in the coordinates of the object
    points_3d, points_2d = defaultdict(list), defaultdict(list)
    for obs in data.observations:
        obj = data.object_of_board(obs.board_id)
        key = (obs.camera_id, obs.frame_id, obj.object_id)
        corners = data.boards[obs.board_id].points_3d[obs.corner_ids]
        points_3d[key].append(transform_points(obj.board_poses[obs.board_id], corners))
        points_2d[key].append(obs.points_2d)

    poses = {}
    for key in points_3d:
        pose, _ = estimate_pose(
            np.concatenate(points_3d[key]), np.concatenate(points_2d[key]), data.cameras[key[0]],
            data.config.ransac_threshold, data.config.number_iterations, data.rng,
        )
        if pose is not None:
            poses[key] = pose
    return poses


def locate_objects_in_groups(data: CalibrationData) -> None:
    """
    Fill `object_poses` of each camera group.

    Several cameras can see the same object. The reference camera is the best source,
    because its own pose is exact. If it doesn't see the object, the other cameras are averaged.

    Args:
        data: Calibration data with objects and camera groups
    """
    camera_from_object = locate_objects_in_cameras(data)
    for group in data.groups.values():
        measurements = defaultdict(dict)  # (frame id, object id) -> camera id -> pose
        for (camera_id, frame_id, object_id), pose in camera_from_object.items():
            if camera_id in group.camera_poses:
                group_from_camera = invert_pose(group.camera_poses[camera_id])
                measurements[frame_id, object_id][camera_id] = group_from_camera @ pose

        group.object_poses = {}
        for key, poses in measurements.items():
            if group.ref_camera_id in poses:
                group.object_poses[key] = poses[group.ref_camera_id]
            else:
                group.object_poses[key] = average_poses(list(poses.values()), data.config.quaternion_averaging)
