"""Tests of the config."""
from __future__ import annotations

# === Standard Libraries ===
from pathlib import Path

# === Third-Party Libraries ===
import pytest

# === Local ===
from mc_calib.config import CalibrationConfig
from mc_calib.errors import CalibrationError
from tests.synthetic import make_config


ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("path", [
    path for path in [*ROOT.glob("configs/**/*.yml"), *ROOT.glob("tests/**/*.yml")]
    if path.name != "charuco_generate.yml" and "tvs_markers" not in path.name   # scene configs: tests/scene
], ids=lambda path: path.stem)
def test_all_configs_can_be_loaded(path: Path) -> None:
    """Every config of the repository is valid, and its paths point to the `data` folder of the repository."""
    config = CalibrationConfig.load(path)
    assert ROOT / "data" in config.images_path.resolve().parents
    assert ROOT / "data" in config.save_path.resolve().parents


@pytest.mark.parametrize("changes", [
    {"camera_names": []},
    {"camera_names": ["cam_0", "cam_0"]},
    {"camera_names": ["0_cam", "cam_1"]},
    {"distortion_per_camera": [0]},
    {"distortion_per_camera": [0, 2]},
    {"square_size_per_board": [0.1]},
    {"intrinsic_sigma_per_camera": [0]},
    {"intrinsic_sigma_per_camera": [-2, 1]},
    {"intrinsic_sigma_per_camera": [0, 1], "fix_intrinsic": 1},
])
def test_wrong_config(tmp_path: Path, changes: dict) -> None:
    """Mistakes in a config give a clear error."""
    with pytest.raises(CalibrationError):
        CalibrationConfig.load(make_config(tmp_path, nb_cameras=2, nb_boards=2, **changes))


def test_old_name_of_images_path(tmp_path: Path) -> None:
    """An old config with "root_path" says what to rename."""
    with pytest.raises(CalibrationError, match="images_path"):
        CalibrationConfig.load(make_config(tmp_path, nb_cameras=2, nb_boards=2, root_path="images"))


@pytest.mark.parametrize(("changes", "expected"), [
    ({}, [-1, -1]),
    ({"fix_intrinsic": 1}, [0, 0]),
    ({"intrinsic_sigma_per_camera": [0, 2.5]}, [0, 2.5]),
])
def test_intrinsic_sigma_per_camera(tmp_path: Path, changes: dict, expected: list[float]) -> None:
    """Without the list, "fix_intrinsic" gives the same sigma to all cameras."""
    config = CalibrationConfig.load(make_config(tmp_path, nb_cameras=2, nb_boards=2, **changes))
    assert config.intrinsic_sigma_per_camera == expected
