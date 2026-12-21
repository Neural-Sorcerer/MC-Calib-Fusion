"""
Step 5: Join Groups
===================

Joins everything that is still separate:
  1. Objects seen at the same time by one camera group are one bigger object.
  2. Camera groups that never see the same object are joined by the hand-eye calibration.

When all boards are in one object and all cameras are in one group, this step does nothing.
"""
from __future__ import annotations

# === Standard Libraries ===
import logging
from collections import Counter, defaultdict
from itertools import combinations, permutations

# === Third-Party Libraries ===
import numpy as np

# === Local ===
from mc_calib.geometry.graph import link_by_relative_poses
from mc_calib.geometry.hand_eye import MIN_FRAMES, calibrate_hand_eye, calibrate_hand_eye_bootstrap
from mc_calib.geometry.poses import invert_pose
from mc_calib.models.calibration_data import CalibrationData
from mc_calib.models.camera_group import CameraGroup
from mc_calib.models.object_3d import Object3D
from mc_calib.steps.object_poses import locate_objects_in_groups
from mc_calib.steps.step_6_refine_groups import refine_groups


__all__ = ["join_groups"]

log = logging.getLogger(__name__)


def join_groups(data: CalibrationData) -> None:
    """
    Join the objects and the camera groups, if there are several of them.

    Args:
        data: Calibration data after step 4
    """
    if len(data.objects) == 1 and len(data.groups) == 1:
        log.info("Nothing to join: all boards are in one object and all cameras are in one group")
        return

    if _join_objects(data):
        refine_groups(data, refine_intrinsics=False)

    if _join_camera_groups(data):
        # One group now sees the objects of both groups, so they can be joined too
        _join_objects(data)
        refine_groups(data, refine_intrinsics=False)


def _join_objects(data: CalibrationData) -> bool:
    """Join objects seen by one camera group in the same frame. Return True if something was joined."""
    relative_poses = defaultdict(list)
    for group in data.groups.values():
        objects_in_frame = defaultdict(dict)
        for (frame_id, object_id), pose in group.object_poses.items():
            objects_in_frame[frame_id][object_id] = pose
        for poses in objects_in_frame.values():
            for object1, object2 in permutations(poses, 2):
                object1_from_object2 = invert_pose(poses[object1]) @ poses[object2]
                relative_poses[object1, object2].append(object1_from_object2)
    if not relative_poses:
        return False

    linked_objects = link_by_relative_poses(list(data.objects), relative_poses, data.config.quaternion_averaging)
    joined_objects = {}
    for new_id, poses in enumerate(linked_objects):
        board_poses = {
            board_id: new_from_old @ old_from_board
            for old_id, new_from_old in poses.items()
            for board_id, old_from_board in data.objects[old_id].board_poses.items()
        }
        joined_objects[new_id] = Object3D(new_id, dict(sorted(board_poses.items())))

    log.info("Joined %d objects into %d", len(data.objects), len(joined_objects))
    data.objects = joined_objects
    locate_objects_in_groups(data)
    return True


def _join_camera_groups(data: CalibrationData) -> bool:
    """Join camera groups with the hand-eye calibration. Return True if something was joined."""
    relative_poses = {}
    for group1, group2 in combinations(data.groups.values(), 2):
        poses1, poses2 = _select_common_frames(group1, group2)
        if len(poses1) < MIN_FRAMES:
            log.warning("Groups %d and %d: not enough common frames", group1.group_id, group2.group_id)
            continue

        if data.config.he_approach == 0:
            group1_from_group2 = calibrate_hand_eye_bootstrap(poses1, poses2, data.rng)
        else:
            group1_from_group2 = calibrate_hand_eye(poses1, poses2)

        # Pairs with more common frames are more reliable, so count the pose once per frame
        relative_poses[group1.group_id, group2.group_id] = [group1_from_group2] * len(poses1)
        relative_poses[group2.group_id, group1.group_id] = [invert_pose(group1_from_group2)] * len(poses1)
    if not relative_poses:
        return False

    linked_groups = link_by_relative_poses(list(data.groups), relative_poses, data.config.quaternion_averaging)
    joined_groups = {}
    for new_id, poses in enumerate(linked_groups):
        camera_poses = {
            camera_id: camera_from_old @ invert_pose(new_from_old)
            for old_id, new_from_old in poses.items()
            for camera_id, camera_from_old in data.groups[old_id].camera_poses.items()
        }
        joined_groups[new_id] = CameraGroup(new_id, dict(sorted(camera_poses.items())))

    log.info("Joined %d camera groups into %d", len(data.groups), len(joined_groups))
    data.groups = joined_groups
    locate_objects_in_groups(data)
    return True


def _select_common_frames(group1: CameraGroup, group2: CameraGroup) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Find the two objects that are seen most often at the same time: one by group 1, the other by group 2.

    Returns:
        poses of object 1 in group 1 and poses of object 2 in group 2, in the same frames
    """
    objects_of_group2 = {object_id for _, object_id in group2.object_poses}
    common_frames = Counter(
        (object1, object2)
        for frame, object1 in group1.object_poses
        for object2 in objects_of_group2
        if (frame, object2) in group2.object_poses
    )
    if not common_frames:
        return [], []

    object1, object2 = common_frames.most_common(1)[0][0]
    frames = [
        frame for frame, object_id in group1.object_poses
        if object_id == object1 and (frame, object2) in group2.object_poses
    ]
    return (
        [group1.object_poses[frame, object1] for frame in frames],
        [group2.object_poses[frame, object2] for frame in frames],
    )
