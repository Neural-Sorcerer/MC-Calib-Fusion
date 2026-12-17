"""
Blender Scenarios
=================

Calibrates from rendered images with known cameras (the same test data as in the original MC-Calib).
Download "Blender_Images" (the link is in README.md) to the `data` folder to run these tests.

    Scenario 1: 2 cameras, one group        Scenario 3: 4 groups without common view
    Scenario 2: 5 cameras, one board        Scenario 4: 2 groups without common view
                                            Scenario 5: 4 cameras around one object
"""
from __future__ import annotations

# === Standard Libraries ===
import dataclasses
from pathlib import Path

# === Third-Party Libraries ===
import numpy as np
import pytest

# === Local ===
from mc_calib import Calibration, CalibrationConfig
from mc_calib.files.yaml_file import read_yaml
from mc_calib.geometry.poses import rotation_angle_deg


CONFIGS = Path(__file__).parent / "configs_for_end2end_tests"
DATA = Path(__file__).parents[1] / "data" / "Blender_Images"
# Blender cameras look along -Z, OpenCV cameras along +Z
OPENCV_FROM_BLENDER = np.diag([1.0, -1, -1, 1])


@pytest.mark.skipif(not DATA.is_dir(), reason="Blender_Images is not downloaded")
@pytest.mark.parametrize("scenario", [1, 2, 3, 4, 5])
def test_blender_scenario(tmp_path: Path, scenario: int) -> None:
    """The cameras must be close to the cameras in Blender."""
    config = CalibrationConfig.load(CONFIGS / f"calib_param_synth_Scenario{scenario}.yml")
    calibration = Calibration(dataclasses.replace(config, save_path=tmp_path))
    error = calibration.run()

    assert error < 0.03
    assert len(calibration.data.groups) == 1
    ground_truth = read_yaml(DATA / f"Scenario_{scenario}" / "GroundTruth.yml")
    for camera_id, camera_from_group in calibration.data.groups[0].camera_poses.items():
        expected_pose = OPENCV_FROM_BLENDER @ ground_truth[f"P_{camera_id + 1}"] @ OPENCV_FROM_BLENDER
        expected_matrix = ground_truth[f"K_{camera_id + 1}"]
        camera_matrix = calibration.data.cameras[camera_id].camera_matrix

        assert rotation_angle_deg(camera_from_group[:3, :3].T @ expected_pose[:3, :3]) < 0.05
        np.testing.assert_allclose(camera_from_group[:3, 3], expected_pose[:3, 3], atol=0.002)
        # The focal length in some ground truth files is 4.1 % away from the rendered images.
        # The C++ version finds the same focal length as this one
        np.testing.assert_allclose(np.diag(camera_matrix), np.diag(expected_matrix), rtol=0.045)
        np.testing.assert_allclose(camera_matrix[:2, 2], expected_matrix[:2, 2], atol=2)
