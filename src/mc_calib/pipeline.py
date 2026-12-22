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

# === Third-Party Libraries ===
import numpy as np

# === Local ===
from mc_calib.config import CalibrationConfig
from mc_calib.console import RESULT, SEPARATOR, TITLE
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
from mc_calib.models.camera import FIXED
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
        self.details_path = config.save_path / "Details"  # all result files except the main one
        self.data = CalibrationData.from_config(config)

    def run(self) -> float:
        """
        Run all steps and save the results to `save_path` of the config.

        Returns:
            Mean reprojection error in pixels. Each object in each image has the same weight
        """
        start = time.perf_counter()
        self.details_path.mkdir(parents=True, exist_ok=True)

        log.log(TITLE, "Step 1/6: Detect boards")
        detect_boards(self.data)
        save_keypoints(self.data, self.details_path / "detected_keypoints_data.yml")

        log.log(TITLE, "Step 2/6: Calibrate intrinsics")
        calibrate_intrinsics(self.data)

        log.log(TITLE, "Step 3/6: Build 3D objects")
        build_objects(self.data)

        log.log(TITLE, "Step 4/6: Build camera groups")
        build_camera_groups(self.data)

        log.log(TITLE, "Step 5/6: Join groups")
        join_groups(self.data)

        log.log(TITLE, "Step 6/6: Refine groups")
        refine_intrinsics = any(camera.intrinsic_sigma != FIXED for camera in self.data.cameras.values())
        log.info("Refining all poses%s", " and intrinsics" if refine_intrinsics else "")
        refine_groups(self.data, refine_intrinsics=refine_intrinsics)

        log.info(SEPARATOR)
        log.log(TITLE, "Save results")
        log.info("Folder: %s", self.config.save_path.resolve())
        errors = self._save_results()

        log.log(TITLE, "Done in %.1f s", time.perf_counter() - start)
        self._log_cameras(errors)
        log.log(RESULT, "Mean reprojection error: %.4f px", mean_of_images(errors))
        return mean_of_images(errors)

    def _log_cameras(self, errors: dict[tuple[int, int, int], np.ndarray]) -> None:
        """Print a table with the reprojection error and the final intrinsics of each camera."""
        width = max(len(camera.name) for camera in self.data.cameras.values())
        log.info("%-*s  images  mean, px  median     min     max    95 %%        fx        fy        cx        cy",
                 width, "")
        for camera in self.data.cameras.values():
            camera_errors = {key: values for key, values in errors.items() if key[1] == camera.camera_id}
            if not camera_errors:
                log.info("%-*s  not calibrated", width, camera.name)
                continue
            log.info("%-*s  %s  %8.2f  %8.2f  %8.2f  %8.2f",
                     width, camera.name, errors_to_text(camera_errors), *camera.intrinsics[:4])
        log.info("%-*s  %s", width, "all", errors_to_text(errors))
        log.info("")

    def _save_results(self) -> dict[tuple[int, int, int], np.ndarray]:
        """Save all result files, return the reprojection errors of each object in each image."""
        folder = self.config.save_path
        save_cameras(self.data, folder / self.config.camera_params_file_name)
        save_objects(self.data, self.details_path / "calibrated_objects_data.yml")
        save_object_poses(self.data, self.details_path / "calibrated_objects_pose_data.yml")
        if self.config.board_poses_file_name is not None:
            save_board_poses(self.data, self.details_path / self.config.board_poses_file_name)
        if self.config.save_detection:
            save_detection_images(self.data, folder / "Detection")
        if self.config.save_reprojection:
            save_reprojection_images(self.data, folder / "Reprojection")
        return save_reprojection_errors(self.data, self.details_path / "reprojection_error_data.yml")


# --- Numbers for the table. The key of the errors is (frame id, camera id, object id) ---

def mean_of_images(errors: dict[tuple[int, int, int], np.ndarray]) -> float:
    """Return the main number of the calibration: mean error, each object in each image has the same weight."""
    return float(np.mean([np.mean(values) for values in errors.values()]))


def errors_to_text(errors: dict[tuple[int, int, int], np.ndarray]) -> str:
    """Return the number of images, the mean error, and median, min, max and 95 % of all corners."""
    nb_images = len({(frame_id, camera_id) for frame_id, camera_id, _ in errors})
    corners = np.concatenate(list(errors.values()))
    median, smallest, biggest, percentile_95 = np.percentile(corners, [50, 0, 100, 95])
    return (f"{nb_images:6d}  {mean_of_images(errors):8.4f}  {median:6.3f}  {smallest:6.3f}  {biggest:6.3f}  "
            f"{percentile_95:6.3f}")
