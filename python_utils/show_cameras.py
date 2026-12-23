"""
Show Cameras
============

Draws the calibrated cameras in 3D and opens the page in the browser:

    python python_utils/show_cameras.py -d path/to/results

If `mc_calib.scene map` found the TVs and wall markers of the rig, they are drawn too.

The page is `show_cameras.html`, this script only puts the cameras and three.js (the 3D library) into it.
So the result is one file: it needs no server and no internet, and can be sent to somebody.
"""
from __future__ import annotations

# === Standard Libraries ===
import argparse
import base64
import json
import webbrowser
from pathlib import Path
from typing import Any

# === Third-Party Libraries ===
import numpy as np

# === Local ===
from mc_calib.errors import CalibrationError
from mc_calib.files.yaml_file import read_yaml
from mc_calib.geometry.poses import transform_points
from mc_calib.models.camera import KANNALA


__all__ = ["load_results", "make_page"]

PAGE = Path(__file__).with_name("show_cameras.html")
THREE = Path(__file__).with_name("three")

CAMERAS_FILE_NAME = "calibrated_cameras_data.yml"
SCENE_FILE_NAMES = [    # the first one that exists is shown, they have the cameras too
    "calibrated_cameras_data_with_TVs_markers.yml",
    "calibrated_cameras_data_with_TVs.yml",
]


def load_results(folder: Path) -> tuple[Path, dict[str, Any]]:
    """
    Read the result file that has the most: cameras + TVs + markers, cameras + TVs, or only cameras.

    A file with TVs is skipped if its cameras are not the ones of `calibrated_cameras_data.yml`: the rig was calibrated
    again after `map`.

    Args:
        folder: Folder with results (save_path)

    Returns:
        Path to the file and its content

    Raises:
        CalibrationError: If the folder has none of the files
    """
    cameras_path = folder / CAMERAS_FILE_NAME
    paths = [folder / name for name in SCENE_FILE_NAMES if (folder / name).is_file()]
    if not paths:
        return cameras_path, read_yaml(cameras_path)
    calibration = read_yaml(cameras_path) if cameras_path.is_file() else None
    for path in paths:
        content = read_yaml(path)
        if calibration is None or _poses(content) == _poses(calibration):
            return path, content
        print(f"⚠️ {path.name} is skipped, its cameras are from an older calibration. Run `mc_calib.scene map` again")
    return cameras_path, calibration


def _poses(content: dict[str, Any]) -> dict[str, list]:
    """Return the pose of each camera of a result file."""
    return {name: node["camera_pose_matrix"].tolist() for name, node in _cameras(content).items()}


def _cameras(content: dict[str, Any]) -> dict[str, dict]:
    """Return only the cameras of a result file."""
    return {name: node for name, node in content.items() if isinstance(node, dict) and "camera_matrix" in node}


def _targets(content: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the TVs and wall markers of a result file: name, kind and the 4 corners in the frame of the cameras."""
    targets = []
    for name, node in content.items():
        if not isinstance(node, dict) or "camera_matrix" in node:
            continue
        if "width_mm" in node:      # TV: origin in the top left corner of the screen
            kind, left, top, width, height = "TV", 0, 0, node["width_mm"], node["height_mm"]
        else:                       # marker: origin in the center
            size = node["size_mm"]
            kind, left, top, width, height = "wall marker", -size / 2, -size / 2, size, size
        corners = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]) * [width, height, 0] + [left, top, 0]
        points = transform_points(node["camera_pose_matrix"], corners)
        targets.append({"name": name, "kind": kind, "corners": points.tolist()})
    return targets


def make_page(cameras: dict[str, dict], targets: list[dict[str, Any]] | None = None) -> str:
    """
    Make the page with the 3D view.

    Args:
        cameras: Camera name -> its values from `calibrated_cameras_data.yml`
        targets: TVs and wall markers, see `_targets`

    Returns:
        HTML page
    """
    content = [
        {
            "name": name,
            "pose": camera["camera_pose_matrix"].tolist(),
            "type": f"{camera['img_width']}x{camera['img_height']} "
                    f"{'fisheye' if camera['distortion_type'] == KANNALA else 'perspective'}",
            "aspect": camera["img_height"] / camera["img_width"],
        }
        for name, camera in cameras.items()
    ]
    page = PAGE.read_text(encoding="utf-8")
    page = page.replace("{{CAMERAS}}", json.dumps(content).replace("<", "\\u003c"))  # a name can't close the script
    page = page.replace("{{TARGETS}}", json.dumps(targets or []).replace("<", "\\u003c"))
    page = page.replace("{{THREE}}", to_data_url(THREE / "three.module.js"))
    return page.replace("{{ORBIT_CONTROLS}}", to_data_url(THREE / "OrbitControls.js"))


def to_data_url(path: Path) -> str:
    """Return the content of a JavaScript file as a link, so the page doesn't need the file."""
    return "data:text/javascript;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> None:
    """Run the script."""
    parser = argparse.ArgumentParser(description="Show the calibrated cameras in 3D in the browser")
    parser.add_argument("-d", "--calib_data", type=Path, required=True, help="Folder with results (save_path)")
    args = parser.parse_args()

    try:
        results_path, content = load_results(args.calib_data)
    except CalibrationError as error:
        raise SystemExit(f"ERROR: {error}") from error
    print(f"Showing {results_path.name}")

    path = args.calib_data.resolve() / "Charts" / "cameras_3d.html"
    path.parent.mkdir(exist_ok=True)
    path.write_text(make_page(_cameras(content), _targets(content)), encoding="utf-8")
    print(f"✅ Saved to {path}")
    webbrowser.open(path.as_uri())


if __name__ == "__main__":
    main()
