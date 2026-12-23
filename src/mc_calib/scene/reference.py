"""
Reference Points
================

Where each camera saw the points of the TVs and wall markers when the scene map was made. The health check compares the
new images with them: the shift of a point is 0 if nothing moved, however good the calibration is.
"""
from __future__ import annotations

# === Standard Libraries ===
from pathlib import Path

# === Third-Party Libraries ===
import numpy as np

# === Local ===
from mc_calib.files.yaml_file import read_yaml, write_yaml
from mc_calib.scene.config import SceneConfig
from mc_calib.scene.detection import Sighting
from mc_calib.scene.rig import RigCamera
from mc_calib.scene.targets import tv_pattern_name


__all__ = ["REFERENCE_FILE", "Reference", "load_reference", "save_reference", "shift_of_points"]

REFERENCE_FILE = Path("Details/detected_TVs_markers_data.yml")      # next to the scene files

Reference = dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]    # (camera, target) -> point ids, pixels


def save_reference(path: Path, config: SceneConfig, sightings: list[Sighting]) -> None:
    """
    Write what each camera sees.

    Args:
        path: Path to the file
        config: Scene config
        sightings: What each camera detected, the checkerboards already named
    """
    content = {"tv_patterns": {tv.name: tv_pattern_name(config, tv) for tv in config.tvs}}
    for s in sightings:
        content.setdefault(s.camera, {})[s.target] = {"point_ids": s.point_ids.tolist(), "pixels": s.pixels}
    path.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(path, content)


def load_reference(path: Path, config: SceneConfig) -> Reference:
    """
    Read what each camera saw. A TV that shows another pattern now is left out: its points are at other places.

    Args:
        path: File written by `save_reference`
        config: Scene config

    Returns:
        Point ids and pixels by camera and target
    """
    content = read_yaml(path)
    old_patterns = content.pop("tv_patterns")
    changed = {tv.name for tv in config.tvs if old_patterns.get(tv.name) != tv_pattern_name(config, tv)}
    return {
        (camera, target): (np.array(points["point_ids"]), points["pixels"])
        for camera, seen in content.items() for target, points in seen.items() if target not in changed
    }


def shift_of_points(
    reference: Reference,
    sighting: Sighting,
    rig_camera: RigCamera,
) -> tuple[float, float] | None:
    """
    Return how far the points of a target moved in the image of one camera since the reference.

    Args:
        reference: What each camera saw before
        sighting: What the camera sees now
        rig_camera: The camera

    Returns:
        Median angle (radians) and median distance (px), None if the camera did not see these points before
    """
    old_ids, old_pixels = reference.get((sighting.camera, sighting.target), (np.empty(0, dtype=int), None))
    _, old_rows, new_rows = np.intersect1d(old_ids, sighting.point_ids, return_indices=True)
    if not len(old_rows):
        return None
    old, new = old_pixels[old_rows], sighting.pixels[new_rows]
    chords = np.linalg.norm(rig_camera.rays(new) - rig_camera.rays(old), axis=1)
    angles = 2 * np.arcsin(np.clip(chords / 2, 0, 1))
    return float(np.median(angles)), float(np.median(np.linalg.norm(new - old, axis=1)))
