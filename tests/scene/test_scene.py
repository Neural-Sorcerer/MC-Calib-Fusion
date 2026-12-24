"""Tests of the scene tool: config, poses of the targets, scene files and health check."""
from __future__ import annotations

# === Standard Libraries ===
from dataclasses import replace
from pathlib import Path

# === Third-Party Libraries ===
import cv2
import numpy as np
import pytest

# === Local ===
from mc_calib.errors import CalibrationError
from mc_calib.files.yaml_file import read_yaml, write_yaml
from mc_calib.geometry.poses import make_pose, rotation_angle_deg
from mc_calib.scene import health, images, mapping
from mc_calib.scene import reference as reference_module
from mc_calib.scene.config import SceneConfig
from mc_calib.scene.fitting import fit_target
from mc_calib.scene.main import _save_patterns
from mc_calib.scene.mapping import IMAGES_FOLDER_NAME, MARKERS_FILE_NAME, TVS_FILE_NAME, map_scene
from mc_calib.scene.targets import all_targets
from tests.scene.scene_synthetic import (
    IMAGE_SIZE,
    make_cameras,
    make_scene_config,
    simulate_sightings,
    target_poses,
    write_calibration,
)
from tests.synthetic import rotation_y


ROOT = Path(__file__).parents[2]
LAB_CONFIG = next(ROOT.glob("configs/*tvs_markers*.yml"))


def test_lab_config_can_be_loaded() -> None:
    """The scene config of the lab is valid."""
    config = SceneConfig.load(LAB_CONFIG)
    assert [tv.name for tv in config.tvs] == ["tv_1", "tv_2", "tv_3"]
    assert len(all_targets(config)) == 3 + 14
    assert ROOT / "data" in config.images_path.resolve().parents
    assert ROOT / "data" in config.save_path.resolve().parents


def test_paths_of_the_config(tmp_path: Path) -> None:
    """The paths are relative to the config. Without save_path the files go next to the calibration file."""
    raw = read_yaml(LAB_CONFIG)
    raw.update(calibration_path="results/cameras.yml", images_path="images", save_path="scene")
    write_yaml(tmp_path / "scene.yml", raw)
    config = SceneConfig.load(tmp_path / "scene.yml")
    assert (config.images_path, config.save_path) == (tmp_path / "images", tmp_path / "scene")

    del raw["images_path"], raw["save_path"]
    write_yaml(tmp_path / "scene.yml", raw)
    config = SceneConfig.load(tmp_path / "scene.yml")
    assert (config.images_path, config.save_path) == (None, tmp_path / "results")


@pytest.mark.parametrize("changes, message", [
    ({"tv_pattern": "chessboard"}, "tv_pattern"),
    ({"tv_pattern": "checkerboard", "num_square_width": 16, "num_square_height": 8}, "180 deg"),
    ({"tv_pattern": "charuco", "charuco_dictionary": "DICT_5X5_50"}, "has only 50"),
    ({"markers": [{"dictionary": "DICT_4X4_50", "ids": [1, 1], "size_mm": 150}]}, "listed twice"),
    ({"tv_pattern": "charuco", "markers": [{"dictionary": "DICT_5X5_1000", "ids": [1], "size_mm": 150}]},
     "the TVs show it"),
    ({"warn_mm": 20}, "warn_mm"),
    ({"root_path": "images"}, "images_path"),
])
def test_wrong_config(tmp_path: Path, changes: dict, message: str) -> None:
    """A wrong scene config is refused with a message that names the problem."""
    raw = read_yaml(LAB_CONFIG)
    write_yaml(tmp_path / "scene.yml", {**raw, **changes})
    with pytest.raises(CalibrationError, match=message):
        SceneConfig.load(tmp_path / "scene.yml")


def test_fit_leaves_out_a_moved_camera() -> None:
    """The pose of a TV is found from all cameras, a camera that moved is left out."""
    config = make_scene_config(Path("unused"))
    cameras, poses = make_cameras(), target_poses(config)
    sightings = simulate_sightings(config, cameras, poses)

    # cam_2 turned by 1 degree after the calibration
    moved = dict(cameras)
    moved["cam_2"] = replace(cameras["cam_2"], ref_from_camera=cameras["cam_2"].ref_from_camera @ make_pose(
        rotation_y(1.0), np.zeros(3)))
    target = all_targets(config)["tv_2"]
    fit = fit_target(target.points, [s for s in sightings if s.target == "tv_2"], moved, 1)

    assert fit.left_out == ["cam_2"]
    assert np.abs(fit.pose[:3, 3] - poses["tv_2"][:3, 3]).max() < 2.0
    assert rotation_angle_deg(fit.pose[:3, :3].T @ poses["tv_2"][:3, :3]) < 0.05


@pytest.mark.parametrize("pattern", ["charuco", "checkerboard"])
def test_map_writes_cameras_tvs_and_markers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pattern: str) -> None:
    """The scene files have the cameras of the calibration and the true poses; the checkerboards get the right TV."""
    cameras = make_cameras()
    for name in cameras:        # blank images, the targets are drawn on them
        (tmp_path / "capture" / name).mkdir(parents=True)
        cv2.imwrite(str(tmp_path / "capture" / name / "00000.png"), np.zeros(IMAGE_SIZE[::-1], np.uint8))
    write_calibration(tmp_path / "calibrated_cameras_data.yml", cameras)
    config = make_scene_config(tmp_path / "calibrated_cameras_data.yml", pattern)
    poses = target_poses(config)
    sightings = simulate_sightings(config, cameras, poses)
    monkeypatch.setattr(mapping, "detect_scene", lambda *args: sightings)

    map_scene(config, tmp_path / "capture")

    calibration = read_yaml(tmp_path / "calibrated_cameras_data.yml")
    with_tvs, with_markers = read_yaml(tmp_path / TVS_FILE_NAME), read_yaml(tmp_path / MARKERS_FILE_NAME)
    assert with_tvs["nb_tv"] == 3 and "nb_marker" not in with_tvs
    assert with_markers["nb_marker"] == 2
    for name in cameras:
        np.testing.assert_array_equal(with_markers[name]["camera_pose_matrix"], calibration[name]["camera_pose_matrix"])
    assert with_tvs["tv_2"]["square_size_mm"] == 105 and with_tvs["tv_1"]["square_size_mm"] == 90
    for name, pose in poses.items():
        assert np.abs(with_markers[name]["camera_pose_matrix"][:3, 3] - pose[:3, 3]).max() < 5.0, name
    assert "tv_1: # small TV on the left (relative to cam_0)" in (tmp_path / TVS_FILE_NAME).read_text()
    for name in cameras:
        drawn = cv2.imread(str(tmp_path / IMAGES_FOLDER_NAME / name / "00000.jpg"))
        assert drawn.shape[:2] == IMAGE_SIZE[::-1] and drawn.any(), name
        assert (tmp_path / IMAGES_FOLDER_NAME / "z_debug" / f"{name}.jpg").is_file(), name


def test_target_that_is_not_detected_is_drawn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A camera that detects nothing gets images with the targets the other cameras found, projected (red)."""
    cameras = make_cameras()
    for name in cameras:
        (tmp_path / "capture" / name).mkdir(parents=True)
        cv2.imwrite(str(tmp_path / "capture" / name / "00000.png"), np.zeros(IMAGE_SIZE[::-1], np.uint8))
    write_calibration(tmp_path / "calibrated_cameras_data.yml", cameras)
    config = make_scene_config(tmp_path / "calibrated_cameras_data.yml")
    poses = target_poses(config)
    sightings = [s for s in simulate_sightings(config, cameras, poses) if s.camera != "cam_0"]
    monkeypatch.setattr(mapping, "detect_scene", lambda *args: sightings)

    map_scene(config, tmp_path / "capture")

    drawn = cv2.imread(str(tmp_path / IMAGES_FOLDER_NAME / "cam_0" / "00000.jpg")).astype(int)
    center = all_targets(config)["tv_2"].points[52]      # not on the axes of the TV
    (x, y), = cameras["cam_0"].project((poses["tv_2"] @ [*center, 1])[None, :3])[0].round().astype(int)
    assert drawn[y, x, 2] > 200 and drawn[y, x, :2].max() < 60, drawn[y, x]


def test_points_where_the_lens_model_folds_are_not_drawn() -> None:
    """A point far from the axis that a folding fisheye model puts back into the image is not in view."""
    camera = make_cameras()["cam_0"]
    camera.camera.distortion_model = 1
    camera.camera.intrinsics = np.array([1000, 1000, 960, 600, 0.0, 0.0, 0.0, -0.05, 0.0])   # folds at 63 deg
    angles = np.radians([20, 85])
    points = np.column_stack([np.sin(angles), np.zeros(2), np.cos(angles)]) * 3000

    pixels, _, is_inside = images._project(camera, points)
    assert np.all((pixels >= 0) & (pixels < IMAGE_SIZE))    # both look fine by their pixels alone
    assert is_inside.tolist() == [True, False]


def test_checkerboard_names_follow_tv_x_order() -> None:
    """TVs of the same size are named by their x: growing or falling along the list of TVs."""
    config = make_scene_config(Path("unused"), "checkerboard")
    cameras, poses = make_cameras(), target_poses(config)
    sightings = simulate_sightings(config, cameras, poses)

    for order, left, right in [("increasing", "tv_1", "tv_3"), ("decreasing", "tv_3", "tv_1")]:
        named = mapping._identify_checkerboards(replace(config, tv_x_order=order), cameras, sightings)
        assert {s.target for s in named} >= {"tv_1", "tv_2", "tv_3"}
        fits = {name: fit_target(all_targets(config)[name].points, [s for s in named if s.target == name], cameras, 1)
                for name in (left, right)}
        assert fits[left].pose[0, 3] < fits[right].pose[0, 3], order


def test_shift_is_zero_on_the_images_of_the_map(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The shift is 0 on the same data and the angle of a camera that turned. A TV with a new pattern is left out."""
    cameras = make_cameras()
    write_calibration(tmp_path / "calibrated_cameras_data.yml", cameras)
    config = make_scene_config(tmp_path / "calibrated_cameras_data.yml")
    poses = target_poses(config)
    monkeypatch.setattr(mapping, "detect_scene", lambda *args: simulate_sightings(config, cameras, poses))
    map_scene(config, tmp_path / "capture")

    def shifts(true_cameras) -> dict[str, list[str]]:
        """Run the check, return "shift mm" and "shift px" of each camera from the table."""
        monkeypatch.setattr(health, "detect_scene", lambda *args: simulate_sightings(config, true_cameras, poses))
        caplog.clear()
        with caplog.at_level("INFO"):
            health.check_scene(config, tmp_path / "capture", tmp_path / MARKERS_FILE_NAME)
        rows = [message.split() for message in caplog.messages if message.startswith("cam_")]
        return {row[0]: row[3:5] for row in rows}

    assert shifts(cameras) == {name: ["0.0", "0.00"] for name in cameras}

    turned = dict(cameras)      # by 0.5 degree: 26.2 mm at 3 m
    turned["cam_1"] = replace(cameras["cam_1"], ref_from_camera=cameras["cam_1"].ref_from_camera @ make_pose(
        rotation_y(0.5), np.zeros(3)))
    found = shifts(turned)
    assert found["cam_0"] == ["0.0", "0.00"] and float(found["cam_1"][0]) == pytest.approx(26.2, abs=1.5)

    reference = reference_module.load_reference(
        tmp_path / reference_module.REFERENCE_FILE, replace(config, num_square_width=9, num_square_height=5))
    assert reference and not any(target.startswith("tv_") for _, target in reference)


def test_status_comes_from_the_shift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A camera with a wrong calibration that did not move since the map is OK, with a warning."""
    cameras = make_cameras()
    turned = dict(cameras)
    turned["cam_1"] = replace(cameras["cam_1"], ref_from_camera=cameras["cam_1"].ref_from_camera @ make_pose(
        rotation_y(0.5), np.zeros(3)))
    write_calibration(tmp_path / "calibrated_cameras_data.yml", cameras)
    config = make_scene_config(tmp_path / "calibrated_cameras_data.yml")
    sightings = simulate_sightings(config, turned, target_poses(config))
    monkeypatch.setattr(mapping, "detect_scene", lambda *args: sightings)
    monkeypatch.setattr(health, "detect_scene", lambda *args: sightings)
    map_scene(config, tmp_path / "capture")

    statuses = health.check_scene(config, tmp_path / "capture", tmp_path / MARKERS_FILE_NAME)

    assert set(statuses.values()) == {"OK"}
    assert any(message.startswith("cam_1 did not move") for message in caplog.messages)


def test_check_saves_its_images_and_removes_the_old_ones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the images of the last check stay, the color of their frame is the status of the camera."""
    cameras = make_cameras()
    for name in cameras:
        (tmp_path / "capture" / name).mkdir(parents=True)
        cv2.imwrite(str(tmp_path / "capture" / name / "00000.png"), np.zeros(IMAGE_SIZE[::-1], np.uint8))
    write_calibration(tmp_path / "calibrated_cameras_data.yml", cameras)
    config = make_scene_config(tmp_path / "calibrated_cameras_data.yml")
    sightings = simulate_sightings(config, cameras, target_poses(config))
    monkeypatch.setattr(mapping, "detect_scene", lambda *args: sightings)
    map_scene(config, tmp_path / "capture")
    turned = dict(cameras)          # cam_1 turned by 0.5 degree, cam_2 sees nothing
    turned["cam_1"] = replace(cameras["cam_1"], ref_from_camera=cameras["cam_1"].ref_from_camera @ make_pose(
        rotation_y(0.5), np.zeros(3)))
    new_sightings = [s for s in simulate_sightings(config, turned, target_poses(config)) if s.camera != "cam_2"]
    monkeypatch.setattr(health, "detect_scene", lambda *args: new_sightings)
    folder = tmp_path / health.IMAGES_FOLDER_NAME
    old_image = folder / "cam_0" / "00007.jpg"
    old_image.parent.mkdir(parents=True)
    old_image.touch()

    health.check_scene(config, tmp_path / "capture", tmp_path / MARKERS_FILE_NAME, folder)

    assert not old_image.exists()
    for name, status in [("cam_0", health.OK), ("cam_1", health.FAIL), ("cam_2", health.NOT_CHECKED)]:
        for path in (folder / name / "00000.jpg", folder / "z_debug" / f"{name}.jpg"):
            corner = cv2.imread(str(path))[-3, 3].astype(int)       # on the frame
            assert np.abs(corner - health.FLAG_COLORS[status]).max() < 10, path


def test_check_finds_a_moved_camera_and_a_moved_tv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A camera that turned fails, a TV that was pushed is reported and does not make the cameras fail."""
    cameras = make_cameras()
    write_calibration(tmp_path / "calibrated_cameras_data.yml", cameras)
    config = make_scene_config(tmp_path / "calibrated_cameras_data.yml")
    poses = target_poses(config)
    monkeypatch.setattr(mapping, "detect_scene", lambda *args: simulate_sightings(config, cameras, poses))
    map_scene(config, tmp_path / "capture")
    map_path = tmp_path / MARKERS_FILE_NAME

    def check(true_cameras, true_poses) -> tuple[int, dict[str, str]]:
        """Run the check on new detections, return the exit code and the status of each camera."""
        new_sightings = simulate_sightings(config, true_cameras, true_poses, seed=1)
        monkeypatch.setattr(health, "detect_scene", lambda *args: new_sightings)
        statuses = health.check_scene(config, tmp_path / "capture", map_path)
        return health.exit_code(statuses), statuses

    # Nothing moved
    assert check(cameras, poses) == (0, {"cam_0": "OK", "cam_1": "OK", "cam_2": "OK"})

    # cam_1 turned by 0.5 degree: 26 mm at 3 m
    turned = dict(cameras)
    turned["cam_1"] = replace(cameras["cam_1"], ref_from_camera=cameras["cam_1"].ref_from_camera @ make_pose(
        rotation_y(0.5), np.zeros(3)))
    code, statuses = check(turned, poses)
    assert code == 2 and statuses == {"cam_0": "OK", "cam_1": "FAIL", "cam_2": "OK"}

    # The same without the reference points: the status comes from the error
    reference_path = tmp_path / reference_module.REFERENCE_FILE
    reference_path.rename(tmp_path / "hidden.yml")
    assert check(turned, poses) == (2, {"cam_0": "OK", "cam_1": "FAIL", "cam_2": "OK"})
    (tmp_path / "hidden.yml").rename(reference_path)

    # tv_2 pushed by 50 mm: the cameras are fine
    pushed = {**poses, "tv_2": make_pose(poses["tv_2"][:3, :3], poses["tv_2"][:3, 3] + [50, 0, 0])}
    assert check(cameras, pushed) == (0, {"cam_0": "OK", "cam_1": "OK", "cam_2": "OK"})


def test_create_patterns(tmp_path: Path) -> None:
    """Every pattern has its own folder with one image per TV."""
    config = SceneConfig.load(LAB_CONFIG)
    _save_patterns(config, tmp_path)
    for pattern in ("charuco", "checkerboard", "apriltag"):
        names = sorted(path.name for path in (tmp_path / pattern).iterdir())
        assert [name[:len(f"tv_1_{pattern}_16x9")] for name in names] == [f"tv_{i}_{pattern}_16x9" for i in (1, 2, 3)]
