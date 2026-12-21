"""
Step 4: Build Camera Groups
===========================

Two cameras see the same object in the same frame -> their relative pose is known -> they belong to one group.
"""
from __future__ import annotations

# === Standard Libraries ===
import logging
from collections import defaultdict
from itertools import permutations

# === Local ===
from mc_calib.geometry.graph import link_by_relative_poses
from mc_calib.geometry.poses import invert_pose
from mc_calib.models.calibration_data import CalibrationData
from mc_calib.models.camera_group import CameraGroup
from mc_calib.steps.object_poses import locate_objects_in_cameras, locate_objects_in_groups
from mc_calib.steps.step_6_refine_groups import refine_groups


__all__ = ["build_camera_groups"]

log = logging.getLogger(__name__)


def build_camera_groups(data: CalibrationData) -> None:
    """
    Fill `data.groups`.

    Args:
        data: Calibration data after step 3
    """
    # --- Relative poses of the cameras that see the same object at the same time ---
    cameras_of_object = defaultdict(dict)
    for (camera_id, frame_id, object_id), pose in locate_objects_in_cameras(data).items():
        cameras_of_object[frame_id, object_id][camera_id] = pose

    relative_poses = defaultdict(list)
    for poses in cameras_of_object.values():
        for camera1, camera2 in permutations(poses, 2):
            camera1_from_camera2 = poses[camera1] @ invert_pose(poses[camera2])
            relative_poses[camera1, camera2].append(camera1_from_camera2)

    # --- Linked cameras form a group ---
    active_cameras = sorted({obs.camera_id for obs in data.observations})
    linked_cameras = link_by_relative_poses(active_cameras, relative_poses, data.config.quaternion_averaging)
    data.groups = {
        i: CameraGroup(i, {camera_id: invert_pose(pose) for camera_id, pose in poses.items()})
        for i, poses in enumerate(linked_cameras)
    }
    for group in data.groups.values():
        log.info("Group %d: %s", group.group_id, ", ".join(data.cameras[i].name for i in group.camera_poses))

    locate_objects_in_groups(data)
    refine_groups(data, refine_intrinsics=False)
