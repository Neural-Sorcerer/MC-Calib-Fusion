"""
Pipeline Tests
==============

Runs the whole calibration on synthetic data and compares the result with the known poses.
"""
from __future__ import annotations

# === Standard Libraries ===
from pathlib import Path

# === Third-Party Libraries ===
import numpy as np
import pytest

# === Local ===
from mc_calib import Calibration, CalibrationConfig
from mc_calib.files.yaml_file import read_yaml, write_yaml
from mc_calib.geometry.poses import invert_pose, make_pose, rotation_angle_deg
from tests.synthetic import INTRINSICS, make_config, rotation_y, simulate


def make_rig(angles: list[float]) -> list[np.ndarray]:
    """Pairs of cameras (20 cm apart), each pair looks in its own direction."""
    poses = []
    for angle in angles:
        for x in (-0.1, 0.1):
            rig_from_camera = make_pose(rotation_y(angle), np.zeros(3)) @ make_pose(rotation_y(-20 * x), [x, 0, 0])
            poses.append(invert_pose(rig_from_camera))
    return poses


def make_board(angle: float, shift: float = 0.0) -> np.ndarray:
    """Board at 1.2 m in the given direction, turned to the cameras."""
    return make_pose(rotation_y(angle), np.zeros(3)) @ make_pose(np.eye(3), [-0.3 + shift, -0.3, 1.2])


def check_results(config_path: Path, camera_from_rig: list[np.ndarray], distortion_model: int = 0) -> None:
    """Compare the saved cameras with the simulated ones. All poses are relative to camera 0."""
    results = read_yaml(config_path.parent / "results" / "calibrated_cameras_data.yml")
    for i, pose in enumerate(camera_from_rig):
        camera = results[f"cam_{i}"]
        expected = camera_from_rig[0] @ invert_pose(pose)
        assert rotation_angle_deg(camera["camera_pose_matrix"][:3, :3].T @ expected[:3, :3]) < 0.05
        np.testing.assert_allclose(camera["camera_pose_matrix"][:3, 3], expected[:3, 3], atol=1e-3)
        np.testing.assert_allclose(camera["camera_matrix"][[0, 1, 0, 1], [0, 1, 2, 2]],
                                   INTRINSICS[distortion_model][:4], atol=1.5)


@pytest.mark.parametrize("distortion_model", [0, 1])
def test_cameras_with_common_view(tmp_path: Path, distortion_model: int) -> None:
    """Two cameras and two boards: one object and one camera group."""
    rig = make_rig([0])
    config_path = make_config(tmp_path, nb_cameras=2, nb_boards=2, distortion_model=distortion_model)
    simulate(config_path, rig, [make_board(0, shift=-0.3), make_board(0, shift=0.3)])

    calibration = Calibration(CalibrationConfig.load(config_path))
    error = calibration.run()

    assert error < 0.08
    assert len(calibration.data.objects) == 1
    check_results(config_path, rig, distortion_model)


@pytest.mark.parametrize("he_approach", [0, 1])
@pytest.mark.parametrize("angles", [[0, 90], [0, 180], [0, 90, 180, 270]])
def test_cameras_without_common_view(tmp_path: Path, angles: list[float], he_approach: int) -> None:
    """Each pair of cameras sees only its own board, the pairs are joined by the hand-eye calibration."""
    rig = make_rig(angles)
    config_path = make_config(tmp_path, nb_cameras=len(rig), nb_boards=len(angles), he_approach=he_approach)
    simulate(config_path, rig, [make_board(angle) for angle in angles])

    calibration = Calibration(CalibrationConfig.load(config_path))
    calibration.run()

    assert len(calibration.data.groups) == 1
    assert len(calibration.data.objects) == 1
    check_results(config_path, rig)


def test_same_input_gives_same_result(tmp_path: Path) -> None:
    """The calibration has a fixed random seed."""
    rig = make_rig([0, 90])
    config_path = make_config(tmp_path, nb_cameras=4, nb_boards=2)
    simulate(config_path, rig, [make_board(0), make_board(90)])

    errors = [Calibration(CalibrationConfig.load(config_path)).run() for _ in range(2)]

    assert errors[0] == errors[1]


def test_only_cameras_are_in_the_main_folder(tmp_path: Path) -> None:
    """The main result is in `save_path`, the supporting files are in `Details`."""
    rig = make_rig([0])
    config_path = make_config(tmp_path, nb_cameras=2, nb_boards=1, board_poses_file_name="board_poses.yml")
    simulate(config_path, rig, [make_board(0)])
    Calibration(CalibrationConfig.load(config_path)).run()

    folder = tmp_path / "results"
    assert {path.name for path in folder.iterdir()} == {"calibrated_cameras_data.yml", "Details"}
    assert {path.name for path in (folder / "Details").iterdir()} == {
        "board_poses.yml", "calibrated_objects_data.yml", "calibrated_objects_pose_data.yml",
        "detected_keypoints_data.yml", "reprojection_error_data.yml",
    }


def test_fixed_intrinsics_do_not_change(tmp_path: Path) -> None:
    """With "fix_intrinsic" the loaded intrinsics are saved without changes."""
    rig = make_rig([0])
    config_path = make_config(tmp_path, nb_cameras=2, nb_boards=1)
    simulate(config_path, rig, [make_board(0)])
    Calibration(CalibrationConfig.load(config_path)).run()
    first = read_yaml(tmp_path / "results/calibrated_cameras_data.yml")

    make_config(
        tmp_path, nb_cameras=2, nb_boards=1, fix_intrinsic=1, save_path="results_fixed",
        cam_params_path="results/calibrated_cameras_data.yml",
    )
    Calibration(CalibrationConfig.load(config_path)).run()
    second = read_yaml(tmp_path / "results_fixed/calibrated_cameras_data.yml")

    for name in ("cam_0", "cam_1"):
        np.testing.assert_array_equal(first[name]["camera_matrix"], second[name]["camera_matrix"])
        np.testing.assert_array_equal(first[name]["distortion_vector"], second[name]["distortion_vector"])


def test_intrinsic_sigma_per_camera(tmp_path: Path) -> None:
    """Start from a principal point 10 px off: sigma 0 keeps it, a tiny sigma keeps it near, -1 finds the true one."""
    rig = make_rig([0])
    config_path = make_config(tmp_path, nb_cameras=2, nb_boards=1)
    simulate(config_path, rig, [make_board(0)])

    fx, fy, cx, cy, *distortion = INTRINSICS[0]
    wrong = np.array([[fx, 0, cx + 10], [0, fy, cy], [0, 0, 1]])
    write_yaml(tmp_path / "initial.yml", {
        f"cam_{i}": {"camera_matrix": wrong, "distortion_vector": np.array([distortion[:5]])} for i in range(2)
    })

    def calibrate(sigmas: list[float]) -> list[np.ndarray]:
        make_config(tmp_path, nb_cameras=2, nb_boards=1, cam_params_path="initial.yml",
                    intrinsic_sigma_per_camera=sigmas)
        calibration = Calibration(CalibrationConfig.load(config_path))
        calibration.run()
        return [camera.camera_matrix for camera in calibration.data.cameras.values()]

    fixed, held = calibrate([0, 0.01])
    np.testing.assert_array_equal(fixed, wrong)
    assert abs(held[0, 2] - (cx + 10)) < 0.5

    free_0, free_1 = calibrate([-1, -1])
    assert abs(free_0[0, 2] - cx) < 1.5
    assert abs(free_1[0, 2] - cx) < 1.5
