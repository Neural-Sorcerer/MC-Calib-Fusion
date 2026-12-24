"""
Calibration Metrics Tests
=========================

Damages a good calibration in a known way, the metrics must show it.
"""
from __future__ import annotations

# === Standard Libraries ===
from pathlib import Path
from typing import Callable

# === Third-Party Libraries ===
import numpy as np
import pytest

# === Local ===
from mc_calib import Calibration, CalibrationConfig
from mc_calib.files.yaml_file import read_yaml, write_yaml
from mc_calib.geometry.poses import invert_pose, make_pose, transform_points
from python_utils.calibration_metrics import Corners, check_boards, evaluate, frames_to_text, measure, print_metrics
from tests.synthetic import IMAGE_SIZE, make_config, rotation_y, simulate


BOARD = make_pose(np.eye(3), [-0.3, -0.3, 1.2])


def calibrate(folder: Path, camera_from_rig: list[np.ndarray], boards: list[np.ndarray], **changes) -> float:
    """Calibrate simulated cameras, the results are in `folder / "results"`. Return the reprojection error."""
    config_path = make_config(folder, nb_cameras=len(camera_from_rig), nb_boards=len(boards), **changes)
    simulate(config_path, camera_from_rig, boards)
    return Calibration(CalibrationConfig.load(config_path)).run()


def change_poses(folder: Path, change: Callable[[str, np.ndarray], None]) -> None:
    """Change the saved camera poses."""
    path = folder / "calibrated_cameras_data.yml"
    content = read_yaml(path)
    for name, values in content.items():
        if name != "nb_camera":
            change(name, values["camera_pose_matrix"])
    write_yaml(path, content)


@pytest.mark.parametrize("distortion_model", [0, 1])
def test_metrics_show_the_damage(tmp_path: Path, distortion_model: int) -> None:
    """Four cameras with a common view: good calibration, wrong scale, one moved camera."""
    rig = [invert_pose(make_pose(rotation_y(-20 * x), [x, 0, 0])) for x in (-0.3, -0.1, 0.1, 0.3)]
    error = calibrate(tmp_path, rig, [BOARD], distortion_model=distortion_model)
    folder = tmp_path / "results"

    # --- Good calibration. The board is 0.5 m, the noise is 0.05 px ---
    good = evaluate(folder)["summary"]
    assert good["reprojection_px"] == pytest.approx(error, abs=1e-6)
    assert good["square_side_error"] < 5e-4
    assert good["board_corner_error"] < 5e-4
    assert abs(good["scale_error_percent"]) < 0.02
    assert good["other_cameras_px"] < 0.12
    assert good["points_3d_percent"] == 100

    board, = evaluate(folder)["boards"]["flatness"]
    assert board["frames"] >= 5
    assert board["bend"] < 1e-3 and not board["is_bent"]

    # --- All distances between the cameras are 1 % longer ---
    def make_longer(_: str, pose: np.ndarray) -> None:
        pose[:3, 3] *= 1.01

    change_poses(folder, make_longer)
    assert evaluate(folder)["summary"]["scale_error_percent"] == pytest.approx(1, abs=0.03)

    # --- One camera is moved by 5 mm. The board keeps its shape, but the other cameras don't agree ---
    def move_camera(name: str, pose: np.ndarray) -> None:
        pose[:3, 3] /= 1.01
        if name == "cam_1":
            pose[1, 3] += 0.005

    change_poses(folder, move_camera)
    bad = evaluate(folder)
    assert bad["summary"]["other_cameras_px"] > 10 * good["other_cameras_px"]
    distances = {name: camera["other_cameras_distance"] for name, camera in bad["cameras"].items()}
    assert max(distances, key=distances.get) == "cam_1"
    assert distances["cam_1"] == pytest.approx(0.005, rel=0.1)


@pytest.mark.parametrize("distortion_model", [0, 1])
def test_wrong_distortion_grows_to_the_image_border(tmp_path: Path, distortion_model: int) -> None:
    """The check of one camera alone finds the camera with a wrong distortion, the other camera stays good."""
    rig = [invert_pose(make_pose(rotation_y(-20 * x), [x, 0, 0])) for x in (-0.1, 0.1)]
    calibrate(tmp_path, rig, [BOARD], distortion_model=distortion_model)
    path = tmp_path / "results" / "calibrated_cameras_data.yml"
    content = read_yaml(path)
    content["cam_1"]["distortion_vector"][0, 0] += 0.05
    write_yaml(path, content)

    measured = measure(tmp_path / "results")

    radius = np.linalg.norm(measured.corners.pixels - np.array(IMAGE_SIZE) / 2, axis=1)
    is_bad_camera = measured.corners.camera_ids == 1
    errors = measured.single_camera_errors
    assert np.mean(errors[~is_bad_camera]) < 0.1
    at_center, at_border = [np.mean(errors[is_bad_camera & mask]) for mask in (radius < 200, radius > 400)]
    assert at_border > 0.3
    # Not zero at the center, because the board pose spreads the error over the whole board
    assert at_border > 1.5 * at_center


def test_cameras_without_common_corners_are_not_checked(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The cameras look in opposite directions: there is nothing to triangulate, and the result must say it."""
    rig = [invert_pose(make_pose(rotation_y(angle), np.zeros(3))) for angle in (0, 180)]
    calibrate(tmp_path, rig, [make_pose(rotation_y(angle), np.zeros(3)) @ BOARD for angle in (0, 180)])

    result = evaluate(tmp_path / "results")

    assert not any(camera["is_checked"] for camera in result["cameras"].values())
    assert result["summary"]["points_3d"] == 0
    assert np.isnan(result["summary"]["square_side_error"])

    # --- The tables and charts work without 3D points too ---
    print_metrics([tmp_path], [result], "m")
    assert "NOT checked: cam_0, cam_1" in capsys.readouterr().out
    pytest.importorskip("matplotlib")
    from python_utils.calibration_charts import save_charts

    save_charts(measure(tmp_path / "results"), tmp_path / "Charts")
    assert len(list((tmp_path / "Charts").glob("*.png"))) == 6


@pytest.mark.parametrize("bend, shift", [(0, 0), (6, 0), (0, 5), (6, 5)])
def test_bent_and_moved_boards_are_found(bend: float, shift: float) -> None:
    """Two boards at an angle, board 1 is bent and moves in the last frames. One is not mistaken for the other."""
    grid_y, grid_x = np.mgrid[0:6, 0:6] * 100.0
    flat = np.stack([grid_x.ravel(), grid_y.ravel(), np.zeros(36)], axis=1)
    second_pose = make_pose(rotation_y(50), [600, 0, 100])
    boards = {0: flat, 1: transform_points(second_pose, flat)}
    bent = flat + np.outer(bend * ((flat[:, 0] - 250) / 250) ** 2, [0, 0, 1])
    lowest = bend * (50 / 250) ** 2     # the two middle columns are not at the center

    rng = np.random.default_rng(0)
    points, keys = [], []
    for frame_id in range(20):
        rig_from_boards = make_pose(rng.uniform(-0.5, 0.5, 3), rng.uniform(-500, 500, 3))
        move = make_pose(np.eye(3), [0, shift if frame_id >= 15 else 0, 0])
        for board_id, shape in ((0, flat), (1, transform_points(move @ second_pose, bent))):
            points.append(transform_points(rig_from_boards, shape) + rng.normal(0, 0.1, (36, 3)))
            keys += [(frame_id, board_id, corner_id) for corner_id in range(36)]
    corners = Corners(np.empty(0), np.empty(0), np.empty(0), np.array(keys))

    result = check_boards(np.concatenate(points), corners, boards, [[0, 1]])

    first, second = result["flatness"]
    assert not first["is_bent"]
    assert second["is_bent"] == (bend > 0)
    assert second["bend"] == pytest.approx(bend - lowest, abs=0.3)
    pair, = result["shifts"]
    assert pair["moved_frames"] == (list(range(15, 20)) if shift else [])
    assert pair["shift_max"] == pytest.approx(shift, abs=0.5)

    # --- Boards that are not fixed together may move ---
    assert not check_boards(np.concatenate(points), corners, boards, [[0], [1]])["shifts"]


@pytest.mark.parametrize("frames, text", [([5], "5"), ([0, 1, 2, 4, 7, 8], "0-2, 4, 7-8")])
def test_frames_are_written_in_a_short_way(frames: list[int], text: str) -> None:
    """Frames in a row are one range."""
    assert frames_to_text(frames) == text
