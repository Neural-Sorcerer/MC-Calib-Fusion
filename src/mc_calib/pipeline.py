"""
Calibration Pipeline
====================

Start reading the code here. The calibration is 6 steps, each one is a file in `steps/`:

    images
      |
      v
    1. detect boards          find the ChArUco corners in each image
      |
      v
    2. calibrate intrinsics   each camera alone: focal length, principal point, distortion
      |
      v
    3. build objects          boards seen together in one image   -> one rigid 3D object
      |
      v
    4. build camera groups    cameras that see the same object    -> one camera group
      |
      v
    5. join groups            cameras that never see the same object are linked by their motion (hand-eye)
      |
      v
    6. refine groups          everything together until the projection error is minimal
      |
      v
    results (*.yml)
"""
from __future__ import annotations

# === Standard Libraries ===
import logging
import time

# === Local ===
from mc_calib.config import CalibrationConfig
from mc_calib.files.result_images import save_detection_images, save_reprojection_images
from mc_calib.files.results import (
    save_board_poses,
    save_cameras,
    save_keypoints,
    save_object_poses,
    save_objects,
    save_reprojection_errors,
)
from mc_calib.models.calibration_data import CalibrationData
from mc_calib.steps.step_1_detect_boards import detect_boards
from mc_calib.steps.step_2_calibrate_intrinsics import calibrate_intrinsics
from mc_calib.steps.step_3_build_objects import build_objects
from mc_calib.steps.step_4_build_camera_groups import build_camera_groups
from mc_calib.steps.step_5_join_groups import join_groups
from mc_calib.steps.step_6_refine_groups import refine_groups


__all__ = ["Calibration"]

log = logging.getLogger(__name__)


class Calibration:
    """Calibration of a multi-camera system, from the images to the result files."""

    def __init__(self, config: CalibrationConfig) -> None:
        """
        Initialize the calibration.

        Args:
            config: Parameters of the calibration
        """
        self.config = config
        self.data = CalibrationData.from_config(config)

    def run(self) -> float:
        """
        Run all steps and save the results to `save_path` of the config.

        Returns:
            Mean reprojection error in pixels
        """
        start = time.perf_counter()
        self.config.save_path.mkdir(parents=True, exist_ok=True)

        log.info("--- Step 1/6: detect boards ---")
        detect_boards(self.data)
        save_keypoints(self.data, self.config.save_path / "detected_keypoints_data.yml")

        log.info("--- Step 2/6: calibrate intrinsics ---")
        calibrate_intrinsics(self.data)

        log.info("--- Step 3/6: build 3D objects ---")
        build_objects(self.data)

        log.info("--- Step 4/6: build camera groups ---")
        build_camera_groups(self.data)

        log.info("--- Step 5/6: join groups ---")
        join_groups(self.data)

        log.info("--- Step 6/6: refine everything ---")
        refine_groups(self.data, refine_intrinsics=not self.config.fix_intrinsic)

        mean_error = self._save_results()
        log.info("Results are in %s", self.config.save_path)
        log.info("Mean reprojection error: %.4f px", mean_error)
        log.info("Calibration took %.1f s", time.perf_counter() - start)
        return mean_error

    def _save_results(self) -> float:
        """Save all result files, return the mean reprojection error."""
        folder = self.config.save_path
        save_cameras(self.data, folder / self.config.camera_params_file_name)
        save_objects(self.data, folder / "calibrated_objects_data.yml")
        save_object_poses(self.data, folder / "calibrated_objects_pose_data.yml")
        if self.config.board_poses_file_name is not None:
            save_board_poses(self.data, folder / self.config.board_poses_file_name)
        if self.config.save_detection:
            save_detection_images(self.data, folder / "Detection")
        if self.config.save_reprojection:
            save_reprojection_images(self.data, folder / "Reprojection")
        return save_reprojection_errors(self.data, folder / "reprojection_error_data.yml")
