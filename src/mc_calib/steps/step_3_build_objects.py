"""
Step 3: Build 3D Objects
========================

Two boards seen in the same image -> their relative pose is known -> they belong to one rigid 3D object.
"""
from __future__ import annotations

# === Standard Libraries ===
import logging
from collections import defaultdict
from itertools import permutations

# === Third-Party Libraries ===
import numpy as np

# === Local ===
from mc_calib.geometry.bundle_adjustment import BundleAdjustment
from mc_calib.geometry.graph import link_by_relative_poses
from mc_calib.geometry.poses import invert_pose
from mc_calib.models.calibration_data import CalibrationData
from mc_calib.models.object_3d import Object3D
from mc_calib.steps.object_poses import locate_objects_in_cameras


__all__ = ["build_objects"]

log = logging.getLogger(__name__)


def build_objects(data: CalibrationData) -> None:
    """
    Fill `data.objects`.

    Args:
        data: Calibration data after step 2
    """
    # --- Relative poses of the boards that are visible in the same image ---
    boards_in_image = defaultdict(list)
    for obs in data.observations:
        boards_in_image[obs.camera_id, obs.frame_id].append(obs)

    relative_poses = defaultdict(list)
    for observations in boards_in_image.values():
        for obs1, obs2 in permutations(observations, 2):
            board1_from_board2 = invert_pose(obs1.camera_from_board) @ obs2.camera_from_board
            relative_poses[obs1.board_id, obs2.board_id].append(board1_from_board2)

    # --- Linked boards form an object ---
    visible_boards = sorted({obs.board_id for obs in data.observations})
    linked_boards = link_by_relative_poses(visible_boards, relative_poses, data.config.quaternion_averaging)
    data.objects = {i: Object3D(i, board_poses) for i, board_poses in enumerate(linked_boards)}
    for obj in data.objects.values():
        log.info("Object %d: boards %s", obj.object_id, ", ".join(map(str, obj.board_poses)))

    _refine_objects(data)


def _refine_objects(data: CalibrationData) -> None:
    """Refine the board poses inside each object that has several boards."""
    camera_from_object = locate_objects_in_cameras(data)
    for obj in data.objects.values():
        if len(obj.board_poses) == 1:
            continue  # nothing to refine, the only board is the origin

        # Each image has its own pose of the object, so the cameras don't move here
        views = {key: pose for key, pose in camera_from_object.items() if key[2] == obj.object_id}
        camera_ids = {camera_id for camera_id, _, _ in views}
        problem = BundleAdjustment(
            cameras=data.cameras,
            camera_poses={camera_id: np.eye(4) for camera_id in camera_ids},
            object_poses=views,
            board_poses=obj.board_poses,
            fixed_cameras=camera_ids,
            fixed_boards={obj.ref_board_id},
            refine_intrinsics=False,
        )
        for obs in data.observations:
            key = (obs.camera_id, obs.frame_id, obj.object_id)
            if obs.board_id in obj.board_poses and key in views:
                points_3d = data.boards[obs.board_id].points_3d[obs.corner_ids]
                problem.add_board_view(obs.camera_id, key, obs.board_id, points_3d, obs.points_2d)
        problem.solve(data.config.number_iterations)
