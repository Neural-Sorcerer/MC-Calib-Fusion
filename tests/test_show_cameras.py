"""
Show Cameras Tests
==================
"""
from __future__ import annotations

# === Standard Libraries ===
import json
import re
from pathlib import Path

# === Third-Party Libraries ===
import numpy as np
import pytest

# === Local ===
from mc_calib.files.yaml_file import write_yaml
from python_utils import show_cameras
from python_utils.show_cameras import load_results, make_page


def test_page_has_all_cameras_and_needs_no_other_files() -> None:
    """The cameras are in the page, a strange name doesn't break it, and nothing is loaded from outside."""
    pose = np.eye(4)
    pose[:3, 3] = [2, -1, 0.5]
    values = {"camera_pose_matrix": pose, "img_width": 640, "img_height": 480, "distortion_type": 1}
    page = make_page({"cam_0": values, "</script>": values})

    content = re.search(r'<script type="application/json" id="cameras">(.*?)</script>', page).group(1)
    first, second = json.loads(content)
    assert (first["name"], second["name"]) == ("cam_0", "</script>")
    assert first["pose"] == pose.tolist()
    assert first["type"] == "640x480 fisheye"
    assert "{{" not in page
    assert not re.search(r"(src|href)=|https?://", page)


def test_the_file_with_the_most_is_shown(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Cameras + TVs + markers, else cameras + TVs, else cameras. A file with older cameras is skipped."""
    cameras = {"nb_camera": 1, "cam_0": {"camera_matrix": np.eye(3), "camera_pose_matrix": np.eye(4)}}
    names = [*show_cameras.SCENE_FILE_NAMES, show_cameras.CAMERAS_FILE_NAME]
    for name in names:
        write_yaml(tmp_path / name, cameras)
    for name in names[:2]:
        assert load_results(tmp_path)[0].name == name
        (tmp_path / name).unlink()
    assert load_results(tmp_path)[0].name == names[2]

    write_yaml(tmp_path / names[0], cameras)
    cameras["cam_0"]["camera_pose_matrix"][0, 3] = 1        # calibrated again after `map`
    write_yaml(tmp_path / names[2], cameras)
    assert load_results(tmp_path)[0].name == names[2]
    assert f"{names[0]} is skipped" in capsys.readouterr().out


def test_tvs_and_markers_are_in_the_page() -> None:
    """The origin of a TV is its top left corner, the origin of a marker is its center."""
    pose = np.eye(4)
    pose[:3, 3] = [10, 20, 30]
    found = show_cameras._targets({
        "nb_tv": 1,
        "cam_0": {"camera_matrix": np.eye(3), "camera_pose_matrix": pose},
        "tv_1": {"width_mm": 1600, "height_mm": 900, "camera_pose_matrix": pose},
        "marker_4x4_50_1": {"size_mm": 100, "camera_pose_matrix": pose},
    })
    assert [(t["name"], t["kind"]) for t in found] == [("tv_1", "TV"), ("marker_4x4_50_1", "wall marker")]
    assert found[0]["corners"] == [[10, 20, 30], [1610, 20, 30], [1610, 920, 30], [10, 920, 30]]
    assert found[1]["corners"] == [[-40, -30, 30], [60, -30, 30], [60, 70, 30], [-40, 70, 30]]
    assert json.dumps(found) in make_page({}, found)
