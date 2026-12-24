"""
Make Initial Intrinsics
=======================

Collects the `calibration.xml` files of Intrinsics-Studio, one per camera, to one file for "cam_params_path":

    python python_utils/make_initial_intrinsics.py data_collection/gt_lab/intrinsics.yml -o path/to/initial.yml

The config says which physical camera is `cam_0`, `cam_1`, ... The XML files don't know it.
"""
from __future__ import annotations

# === Standard Libraries ===
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

# === Third-Party Libraries ===
import numpy as np

# === Local ===
from mc_calib.errors import CalibrationError
from mc_calib.files.yaml_file import read_yaml, write_yaml
from mc_calib.models.camera import BROWN, KANNALA


__all__ = ["collect_intrinsics"]

# Name in the XML -> distortion model and its number of parameters
MODELS = {"pinhole": (BROWN, 5), "fisheye": (KANNALA, 4)}

SESSION_TIME = "????-??-??_??-??-??"  # session_2026-11-25_15-40-24_<serial>


def collect_intrinsics(config_path: Path) -> dict[str, Any]:
    """
    Collect the intrinsics of all cameras of the config.

    Args:
        config_path: Path to the config, for example `data_collection/gt_lab/intrinsics.yml`

    Returns:
        Content of `calibrated_cameras_data_initial.yml`, all camera poses are identity
    """
    config = read_yaml(config_path)
    sessions_path = config_path.parent / config["sessions_path"]
    content = {"nb_camera": len(config["cameras"])}
    for name, source in config["cameras"].items():
        if source.endswith(".yml"):
            intrinsics = _read_yml(config_path.parent / source, name)
        else:
            intrinsics = _read_xml(_find_xml(sessions_path, source))
        content[name] = {**intrinsics, "camera_group": 0, "camera_pose_matrix": np.eye(4)}
    return content


def _find_xml(sessions_path: Path, serial: str) -> Path:
    """Find the calibration of the newest calibrated session of this camera."""
    paths = sorted(sessions_path.glob(f"session_{SESSION_TIME}_{serial}/*/calibration.xml"))
    if not paths:
        raise CalibrationError(f"No session_*_{serial}/*/calibration.xml in {sessions_path.resolve()}")
    newest = [path for path in paths if path.parents[1] == paths[-1].parents[1]]
    if len(newest) > 1:
        raise CalibrationError(f"Several calibrations in one session, keep one: {', '.join(map(str, newest))}")
    return newest[0]


def _read_xml(path: Path) -> dict[str, Any]:
    """Read the intrinsics from a file of Intrinsics-Studio."""
    root = ET.parse(path).getroot()
    fx, fy, cx, cy = (float(root.findtext(f"camera_matrix/{key}")) for key in ("fx", "fy", "ppx", "ppy"))
    distortion = [float(coeff.text) for coeff in root.find("distortion_coefficients")]
    model, nb_distortion = MODELS[root.findtext("camera_model")]
    if len(distortion) != nb_distortion:
        raise CalibrationError(f"{path}: {len(distortion)} distortion parameters, expected {nb_distortion}")
    return {
        "source": path.parents[1].name,
        "camera_matrix": np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]),
        "distortion_vector": np.array([distortion]),
        "distortion_type": model,
        "img_width": int(root.findtext("image_size/width")),
        "img_height": int(root.findtext("image_size/height")),
    }


def _read_yml(path: Path, name: str) -> dict[str, Any]:
    """Take the intrinsics of one camera from a file in the format of `calibrated_cameras_data.yml`."""
    content = read_yaml(path)
    if name not in content:
        raise CalibrationError(f"Camera \"{name}\" not found in {path}")
    keys = ("camera_matrix", "distortion_vector", "distortion_type", "img_width", "img_height")
    return {"source": path.name, **{key: content[name][key] for key in keys}}


def main() -> None:
    """Run the script."""
    parser = argparse.ArgumentParser(description="Collect the intrinsics of all cameras to one file")
    parser.add_argument("config", type=Path, help="Which calibration belongs to which camera")
    parser.add_argument("-o", "--output", type=Path, required=True, help="File to create")
    args = parser.parse_args()

    try:
        if args.output.exists():
            raise CalibrationError(f"{args.output} already exists, delete it or choose another name")
        content = collect_intrinsics(args.config)
    except CalibrationError as error:
        raise SystemExit(f"ERROR: {error}") from error
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(args.output, content)

    cameras = {name: values for name, values in content.items() if name != "nb_camera"}
    for name, values in cameras.items():
        fx, cx, cy = values["camera_matrix"][[0, 0, 1], [0, 2, 2]]
        size = f"{values['img_width']}x{values['img_height']}"
        print(f"{name:<14} {size:<10} fx {fx:8.2f}   cx {cx:8.2f}   cy {cy:8.2f}   {values['source']}")
    print("\nFor the calibration config, the order must be the same in both lists:")
    print("camera_names: [" + ", ".join(f"\"{name}\"" for name in cameras) + "]")
    print("distortion_per_camera: " + str([values["distortion_type"] for values in cameras.values()]))
    print(f"\n✅ Saved to {args.output}")


if __name__ == "__main__":
    main()
