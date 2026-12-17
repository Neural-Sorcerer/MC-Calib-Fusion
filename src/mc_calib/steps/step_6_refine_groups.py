"""
Step 6: Refine Groups
=====================

Refines everything together: camera poses, board poses, object poses and (in the end) the intrinsics.
Steps 4 and 5 also call it after each change, but with fixed intrinsics.
"""
from __future__ import annotations

# === Local ===
from mc_calib.geometry.bundle_adjustment import BundleAdjustment
from mc_calib.models.calibration_data import CalibrationData


__all__ = ["refine_groups"]


def refine_groups(data: CalibrationData, refine_intrinsics: bool) -> None:
    """
    Run the bundle adjustment of each camera group.

    Args:
        data: Calibration data with objects and camera groups
        refine_intrinsics: True to refine also the intrinsics of the cameras
    """
    for group in data.groups.values():
        # Each visible object of each frame has its own pose, its key is (frame id, object id)
        visible_objects = {object_id for _, object_id in group.object_poses}
        board_poses = {
            board_id: pose
            for object_id in sorted(visible_objects)
            for board_id, pose in data.objects[object_id].board_poses.items()
        }
        problem = BundleAdjustment(
            cameras=data.cameras,
            camera_poses=group.camera_poses,
            object_poses=group.object_poses,
            board_poses=board_poses,
            fixed_cameras={group.ref_camera_id},
            fixed_boards={data.objects[object_id].ref_board_id for object_id in visible_objects},
            refine_intrinsics=refine_intrinsics,
        )
        for obs in data.observations:
            object_key = (obs.frame_id, data.object_of_board(obs.board_id).object_id)
            if obs.camera_id in group.camera_poses and object_key in group.object_poses:
                points_3d = data.boards[obs.board_id].points_3d[obs.corner_ids]
                problem.add_board_view(obs.camera_id, object_key, obs.board_id, points_3d, obs.points_2d)
        problem.solve(data.config.number_iterations)

        # The boards of all objects were refined in one dict, put them back to their objects
        for board_id, pose in board_poses.items():
            data.object_of_board(board_id).board_poses[board_id] = pose
