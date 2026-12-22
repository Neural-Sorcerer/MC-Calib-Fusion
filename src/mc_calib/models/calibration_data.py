"""
Calibration Data
================

Everything the pipeline knows at the moment. Each step reads it and adds or improves something.
"""
from __future__ import annotations

# === Standard Libraries ===
from dataclasses import dataclass, field

# === Third-Party Libraries ===
import numpy as np

# === Local ===
from mc_calib.config import CalibrationConfig
from mc_calib.geometry.poses import transform_points
from mc_calib.models.board import Board, BoardObservation, create_charuco_boards
from mc_calib.models.camera import Camera
from mc_calib.models.camera_group import CameraGroup
from mc_calib.models.object_3d import Object3D


__all__ = ["CalibrationData"]


@dataclass
class CalibrationData:
    """Input and current results of the calibration."""

    config: CalibrationConfig
    boards: dict[int, Board]
    cameras: dict[int, Camera]
    observations: list[BoardObservation] = field(default_factory=list)  # filled in step 1
    objects: dict[int, Object3D] = field(default_factory=dict)          # filled in step 3
    groups: dict[int, CameraGroup] = field(default_factory=dict)        # filled in step 4

    # Fixed seed: the same input always gives the same result
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    @classmethod
    def from_config(cls, config: CalibrationConfig) -> CalibrationData:
        """Create the boards and cameras described in the config."""
        charuco_boards = create_charuco_boards(config.boards)
        boards = {
            board_id: Board(board_id, charuco_boards[pattern], config.boards.square_size[pattern])
            for board_id, pattern in enumerate(config.boards.used_patterns)
        }
        cameras = {
            camera_id: Camera(camera_id, name, distortion_model, sigma)
            for camera_id, (name, distortion_model, sigma) in enumerate(
                zip(config.camera_names, config.distortion_per_camera, config.intrinsic_sigma_per_camera)
            )
        }
        return cls(config, boards, cameras)

    def object_of_board(self, board_id: int) -> Object3D:
        """Return the 3D object that contains the board."""
        return next(obj for obj in self.objects.values() if board_id in obj.board_poses)

    def project_observation(self, group: CameraGroup, observation: BoardObservation) -> np.ndarray | None:
        """
        Project the corners of a detected board to the image with the current calibration.

        Args:
            group: Camera group that contains the camera
            observation: Detected board

        Returns:
            (N, 2) pixels, or None if the pose of the object is not known in this frame
        """
        obj = self.object_of_board(observation.board_id)
        group_from_object = group.object_poses.get((observation.frame_id, obj.object_id))
        if group_from_object is None:
            return None
        camera_from_board = (
            group.camera_poses[observation.camera_id] @ group_from_object @ obj.board_poses[observation.board_id]
        )
        corners = self.boards[observation.board_id].points_3d[observation.corner_ids]
        return self.cameras[observation.camera_id].project(transform_points(camera_from_board, corners))
