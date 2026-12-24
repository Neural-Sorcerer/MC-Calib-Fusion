"""
Validate Calibration Tests
==========================

Simulated images of a board that was not used for the calibration. The cameras are known, so the errors are known too.
"""
from __future__ import annotations

# === Standard Libraries ===
from pathlib import Path

# === Third-Party Libraries ===
import numpy as np
import pytest

# === Local ===
from mc_calib import CalibrationConfig
from mc_calib.errors import CalibrationError
from mc_calib.files.results import save_keypoints
from mc_calib.files.yaml_file import read_yaml, write_yaml
from mc_calib.geometry.poses import invert_pose, make_pose, transform_points
from mc_calib.models.board import BoardObservation
from mc_calib.models.calibration_data import CalibrationData
from python_utils.validate_calibration import validate
from tests.synthetic import IMAGE_SIZE, INTRINSICS, make_config, rotation_y


NOISE = 0.05            # pixels
NB_FRAMES = 10
CAMERAS = 4             # the second half is fisheye


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    """Write a calibration of 4 cameras (mm) and the corners that they see on a 5x5 board of 120 mm squares."""
    path = make_config(
        tmp_path, nb_cameras=CAMERAS, nb_boards=1, number_x_square=5, number_y_square=5, square_size=120,
        distortion_per_camera=[0, 0, 1, 1], cam_params_path="calibration/calibrated_cameras_data.yml",
    )
    data = CalibrationData.from_config(CalibrationConfig.load(path))
    rng = np.random.default_rng(0)

    calibration, poses = {"nb_camera": CAMERAS}, []
    for camera, x in zip(data.cameras.values(), (-450, -150, 150, 450)):
        camera.image_size = IMAGE_SIZE
        camera.intrinsics = np.array(INTRINSICS[camera.distortion_model], dtype=float)
        poses.append(make_pose(rotation_y(-0.02 * x), [x, 0, 0]))
        calibration[camera.name] = {
            "camera_matrix": camera.camera_matrix, "distortion_vector": camera.distortion[None],
            "distortion_type": camera.distortion_model, "img_width": IMAGE_SIZE[0], "img_height": IMAGE_SIZE[1],
            "camera_pose_matrix": poses[-1],
        }
    (tmp_path / "calibration").mkdir()
    write_yaml(tmp_path / "calibration" / "calibrated_cameras_data.yml", calibration)

    board = data.boards[0]
    for frame_id in range(NB_FRAMES):
        ref_from_board = make_pose(rng.uniform(-0.4, 0.4, 3), [-240, -240, 1700] + rng.uniform(-100, 100, 3))
        for camera, ref_from_camera in zip(data.cameras.values(), poses):
            pixels = camera.project(transform_points(invert_pose(ref_from_camera) @ ref_from_board, board.points_3d))
            data.observations.append(BoardObservation(
                camera.camera_id, frame_id, 0, pixels + rng.normal(0, NOISE, pixels.shape), np.arange(len(pixels)),
                Path(f"{frame_id:05d}.png"),
            ))
    save_keypoints(data, data.config.keypoints_path)
    return path


def change_calibration(config_path: Path, camera: str, key: str, index: tuple[int, int], change: float) -> None:
    """Add a number to one value of the calibration."""
    path = config_path.parent / "calibration" / "calibrated_cameras_data.yml"
    content = read_yaml(path)
    content[camera][key][index] += change
    write_yaml(path, content)


def test_good_calibration_has_only_the_noise(config_path: Path) -> None:
    """The board is not the one of the calibration, but the errors are the noise of the corners. Nothing is changed."""
    calibration_path = config_path.parent / "calibration" / "calibrated_cameras_data.yml"
    before = calibration_path.read_bytes()

    result = validate(config_path)

    expected = NOISE * np.sqrt(np.pi / 2)   # mean length of 2D noise
    for numbers in result["cameras"].values():
        assert numbers["checked_images"] == NB_FRAMES
        assert numbers["all_px"] == pytest.approx(expected, rel=0.25)
        assert numbers["others_px"] == pytest.approx(expected, rel=0.4)
        assert numbers["alone_px"] < 1.1 * expected
    assert calibration_path.read_bytes() == before
    assert (config_path.parent / "results" / "validation.json").is_file()


def test_moved_camera_is_found(config_path: Path) -> None:
    """A camera that is 5 mm away from its calibrated place is the worst one, but alone it is still good."""
    change_calibration(config_path, "cam_1", "camera_pose_matrix", (1, 3), 5)

    cameras = validate(config_path)["cameras"]

    assert max(cameras, key=lambda name: cameras[name]["others_distance"]) == "cam_1"
    assert cameras["cam_1"]["others_distance"] == pytest.approx(5, rel=0.1)
    assert cameras["cam_1"]["alone_px"] < 0.1


def test_wrong_intrinsics_are_found(config_path: Path) -> None:
    """A wrong distortion is visible in the check of one camera alone."""
    change_calibration(config_path, "cam_1", "distortion_vector", (0, 0), 0.3)

    cameras = validate(config_path)["cameras"]

    assert max(cameras, key=lambda name: cameras[name]["alone_px"]) == "cam_1"
    assert cameras["cam_1"]["alone_px"] > 3 * cameras["cam_0"]["alone_px"]


def test_camera_far_away_is_not_hidden(config_path: Path) -> None:
    """A camera that is completely wrong is left out of the pose of the board, but stays in the table."""
    change_calibration(config_path, "cam_3", "camera_pose_matrix", (1, 3), 100)

    cameras = validate(config_path)["cameras"]

    assert cameras["cam_3"]["all_px"] > 5
    assert cameras["cam_3"]["others_px"] > 5
    assert cameras["cam_0"]["others_px"] < 0.2


def test_wrong_configs_are_refused(config_path: Path) -> None:
    """The files of the calibration can't be overwritten, and each camera must be calibrated."""
    config = read_yaml(config_path)
    for change, message in (
        ({"save_path": "calibration"}, "save_path"),
        ({"camera_names": ["cam_0", "cam_1", "cam_2", "cam_9"]}, "cam_9"),
    ):
        write_yaml(config_path, {**config, **change})
        with pytest.raises(CalibrationError, match=message):
            validate(config_path)
