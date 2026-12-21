"""
Show Cameras
============

Draws the calibrated cameras in 3D and opens the page in the browser:

    python python_utils/show_cameras.py -d path/to/results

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

# === Local ===
from mc_calib.errors import CalibrationError
from mc_calib.files.yaml_file import read_yaml
from mc_calib.models.camera import KANNALA


__all__ = ["make_page"]

PAGE = Path(__file__).with_name("show_cameras.html")
THREE = Path(__file__).with_name("three")


def make_page(cameras: dict[str, dict]) -> str:
    """
    Make the page with the 3D view.

    Args:
        cameras: Camera name -> its values from `calibrated_cameras_data.yml`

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
        content = read_yaml(args.calib_data / "calibrated_cameras_data.yml")
    except CalibrationError as error:
        raise SystemExit(f"ERROR: {error}") from error
    cameras = {name: values for name, values in content.items() if name != "nb_camera"}

    path = args.calib_data.resolve() / "Charts" / "cameras_3d.html"
    path.parent.mkdir(exist_ok=True)
    path.write_text(make_page(cameras), encoding="utf-8")
    print(f"✅ Saved to {path}")
    webbrowser.open(path.as_uri())


if __name__ == "__main__":
    main()
