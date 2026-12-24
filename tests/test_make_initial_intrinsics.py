"""
Make Initial Intrinsics Tests
=============================

Collects XML files in the format of Intrinsics-Studio.
"""
from __future__ import annotations

# === Standard Libraries ===
from pathlib import Path

# === Third-Party Libraries ===
import numpy as np
import pytest

# === Local ===
from mc_calib.errors import CalibrationError
from mc_calib.files.yaml_file import read_yaml, write_yaml
from python_utils.make_initial_intrinsics import collect_intrinsics, main


def save_xml(folder: Path, session: str, fx: float, model: str, distortion: list[float]) -> None:
    """Save `calibration.xml` of one session."""
    path = folder / "sessions" / session / "calib" / "calibration.xml"
    path.parent.mkdir(parents=True)
    coeffs = "".join(f"<coeff_{i}>{value}</coeff_{i}>" for i, value in enumerate(distortion))
    path.write_text(
        "<camera_calibration><image_size><width>640</width><height>480</height></image_size>"
        f"<camera_matrix><fx>{fx}</fx><fy>501.5</fy><ppx>320.25</ppx><ppy>240.75</ppy></camera_matrix>"
        f"<distortion_coefficients>{coeffs}</distortion_coefficients>"
        f"<camera_model>{model}</camera_model></camera_calibration>", encoding="utf-8",
    )


def save_config(folder: Path, cameras: dict[str, str]) -> Path:
    """Save the config of the script."""
    path = folder / "config.yml"
    write_yaml(path, {"sessions_path": "sessions", "cameras": cameras})
    return path


def test_collect_intrinsics_reads_both_models_and_yml(tmp_path):
    save_xml(tmp_path, "session_2026-01-01_10-00-00_A-1", 500.5, "fisheye", [0.1, 0.2, 0.3, 0.4])
    save_xml(tmp_path, "session_2026-01-01_11-00-00_B-1", 600.5, "pinhole", [0.1, 0.2, 0.3, 0.4, 0.5])
    config_path = save_config(tmp_path, {"cam_0": "A-1", "cam_1": "B-1"})
    write_yaml(tmp_path / "first.yml", collect_intrinsics(config_path))

    # The second file takes one camera from the first one
    content = collect_intrinsics(save_config(tmp_path, {"cam_0": "B-1", "cam_1": "first.yml"}))
    write_yaml(tmp_path / "second.yml", content)
    content = read_yaml(tmp_path / "second.yml")

    assert content["nb_camera"] == 2
    for name in ("cam_0", "cam_1"):
        camera = content[name]
        np.testing.assert_array_equal(camera["camera_matrix"], [[600.5, 0, 320.25], [0, 501.5, 240.75], [0, 0, 1]])
        np.testing.assert_array_equal(camera["distortion_vector"], [[0.1, 0.2, 0.3, 0.4, 0.5]])
        np.testing.assert_array_equal(camera["camera_pose_matrix"], np.eye(4))
        assert (camera["distortion_type"], camera["img_width"], camera["img_height"]) == (0, 640, 480)
    assert read_yaml(tmp_path / "first.yml")["cam_0"]["distortion_type"] == 1


def test_collect_intrinsics_uses_newest_session(tmp_path):
    save_xml(tmp_path, "session_2026-02-01_10-00-00_A-1", 700, "fisheye", [0, 0, 0, 0])
    save_xml(tmp_path, "session_2026-01-01_10-00-00_A-1", 500, "fisheye", [0, 0, 0, 0])
    content = collect_intrinsics(save_config(tmp_path, {"cam_0": "A-1"}))
    assert content["cam_0"]["camera_matrix"][0, 0] == 700


def test_collect_intrinsics_raises_when_camera_has_no_calibration(tmp_path):
    save_xml(tmp_path, "session_2026-01-01_10-00-00_A-12", 500, "fisheye", [0, 0, 0, 0])
    with pytest.raises(CalibrationError, match="session_.*_A-1/"):
        collect_intrinsics(save_config(tmp_path, {"cam_0": "A-1"}))


def test_main_does_not_overwrite_existing_file(tmp_path, monkeypatch):
    save_xml(tmp_path, "session_2026-01-01_10-00-00_A-1", 500, "fisheye", [0, 0, 0, 0])
    config_path = save_config(tmp_path, {"cam_0": "A-1"})
    output = tmp_path / "initial.yml"
    output.write_text("old", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["script", str(config_path), "-o", str(output)])

    with pytest.raises(SystemExit, match="already exists"):
        main()
    assert output.read_text(encoding="utf-8") == "old"
