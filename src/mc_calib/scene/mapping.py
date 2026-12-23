"""
Scene Map
=========

Finds the poses of the TVs and of the wall markers, and writes them next to the cameras:

    calibrated_cameras_data_with_TVs.yml            cameras + TVs
    calibrated_cameras_data_with_TVs_markers.yml    cameras + TVs + wall markers
    Details/detected_TVs_markers_data.yml           where each camera saw the points, for the health check
    TVs_markers/<camera>/                           images with the found TVs and markers drawn on them
    TVs_markers/z_debug/<camera>.jpg                the first of these images of every camera, in one folder
"""
from __future__ import annotations

# === Standard Libraries ===
import logging
import re
from collections import defaultdict
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from typing import Any

# === Third-Party Libraries ===
import numpy as np

# === Local ===
from mc_calib.console import RESULT, TITLE
from mc_calib.errors import CalibrationError
from mc_calib.files.yaml_file import write_yaml
from mc_calib.geometry.poses import transform_points
from mc_calib.scene.config import CHECKERBOARD, SceneConfig
from mc_calib.scene.detection import CHECKERBOARD_TARGET, Sighting, detect_scene
from mc_calib.scene.fitting import TargetFit, fit_target, reprojection_errors, single_camera_poses
from mc_calib.scene.images import save_scene_images
from mc_calib.scene.reference import REFERENCE_FILE, save_reference
from mc_calib.scene.rig import RigCamera, load_rig
from mc_calib.scene.targets import TV, Target, all_targets, marker_config, square_size_mm, tv_points


__all__ = ["MARKERS_FILE_NAME", "TVS_FILE_NAME", "map_scene"]

log = logging.getLogger(__name__)

TVS_FILE_NAME = "calibrated_cameras_data_with_TVs.yml"
MARKERS_FILE_NAME = "calibrated_cameras_data_with_TVs_markers.yml"
IMAGES_FOLDER_NAME = "TVs_markers"     # images with the TVs and markers drawn, next to the files
MIN_CAMERAS_MARKER = 2      # one camera can't measure the distance of a small marker well
SAME_BOARD = 0.01           # two cameras see the same checkerboard if they place it this close (share of distance)


def map_scene(config: SceneConfig, capture_path: Path, output_folder: Path | None = None) -> None:
    """
    Find the poses of the TVs and of the wall markers and write the two scene files.

    Args:
        config: Scene config
        capture_path: Folder with one image folder per camera, the TVs show their boards
        output_folder: Folder for the files, by default the folder of the calibration file

    Raises:
        CalibrationError: If no TV and no marker could be located
    """
    cameras, calibration = load_rig(config.calibration_path)
    output_folder = output_folder or config.calibration_path.parent

    log.log(TITLE, "Detecting the TVs and the wall markers in %s", capture_path)
    sightings = detect_scene(config, cameras, capture_path)
    if config.tv_pattern == CHECKERBOARD:
        sightings = _identify_checkerboards(config, cameras, sightings)

    log.log(TITLE, "Finding the poses (frame of the calibration, mm)")
    targets = all_targets(config)
    fits = {}
    for name, target in targets.items():
        seen = [s for s in sightings if s.target == name]
        fit = fit_target(target.points, seen, cameras, 1 if target.kind == TV else MIN_CAMERAS_MARKER)
        if fit is not None:
            fits[name] = fit
        elif seen:
            log.warning("%s: seen by %s, not enough to find its pose", name, ", ".join(s.camera for s in seen))
    if not fits:
        raise CalibrationError("No TV and no marker could be located")
    _log_fits(targets, fits, sightings, cameras)
    for tv in config.tvs:
        if tv.name not in fits:
            log.warning("%s was not found, it is not in the scene files", tv.name)

    # --- Write the files ---
    output_folder.mkdir(parents=True, exist_ok=True)
    origin = next((name for name, c in cameras.items() if np.allclose(c.ref_from_camera, np.eye(4))), "the origin")
    camera_nodes = {name: node for name, node in calibration.items() if name in cameras}
    tv_nodes = {tv.name: _tv_node(config, tv.name, fits[tv.name]) for tv in config.tvs if tv.name in fits}
    marker_nodes = {
        name: _marker_node(config, name, fit) for name, fit in fits.items() if targets[name].kind != TV
    }
    comments = {tv.name: tv.note for tv in config.tvs}
    comments.update({name: marker_config(config, name).place for name in marker_nodes})
    comments = {name: f"{note} (relative to {origin})".strip() for name, note in comments.items()}

    tvs_path, markers_path = output_folder / TVS_FILE_NAME, output_folder / MARKERS_FILE_NAME
    header = {"nb_camera": len(camera_nodes), "nb_tv": len(tv_nodes)}
    _write_with_comments(tvs_path, {**header, **camera_nodes, **tv_nodes}, comments)
    _write_with_comments(
        markers_path, {**header, "nb_marker": len(marker_nodes), **camera_nodes, **tv_nodes, **marker_nodes}, comments,
    )
    save_reference(output_folder / REFERENCE_FILE, config, sightings)
    log.log(RESULT, "Saved %s and %s", tvs_path, markers_path.name)
    save_scene_images(config, cameras, capture_path, targets, fits, sightings, output_folder / IMAGES_FOLDER_NAME)
    log.log(RESULT, "Saved the images to %s", output_folder / IMAGES_FOLDER_NAME)


def _identify_checkerboards(
    config: SceneConfig,
    cameras: dict[str, RigCamera],
    sightings: list[Sighting],
) -> list[Sighting]:
    """
    Find which TV shows each checkerboard: all TVs show the same board, so only the geometry can tell.

    A board seen by one camera has a known shape but unknown size: with the square size of the wrong TV it is placed
    too near or too far, by a different amount for each camera. Two cameras that see the same board place it at the
    same spot with the right size only. TVs with the same size are told apart by their x in the frame of the
    calibration: along the list of TVs x grows or falls, as `tv_x_order` says. A board that no other camera confirms
    can't be used.
    """
    boards = [s for s in sightings if s.target == CHECKERBOARD_TARGET]
    others = [s for s in sightings if s.target != CHECKERBOARD_TARGET]
    if not boards or not config.tvs:
        return others
    sizes = sorted({square_size_mm(config, tv) for tv in config.tvs})
    unit_points = tv_points(config, config.tvs[0]) / square_size_mm(config, config.tvs[0])

    # --- Where each camera alone places each board, for each possible size ---
    centers = np.zeros((len(boards), len(sizes), 3))
    for i, board in enumerate(boards):
        rig_camera = cameras[board.camera]
        for k, size in enumerate(sizes):
            points = unit_points * size
            pose = min(
                single_camera_poses(points, board, rig_camera),
                key=lambda p: float(np.median(reprojection_errors(p, points, board, rig_camera))),
            )
            centers[i, k] = transform_points(pose, points.mean(axis=0, keepdims=True))[0]
    distances = np.linalg.norm(centers - np.array([cameras[b.camera].center for b in boards])[:, None], axis=2)

    # --- Pairs of cameras that see the same board: the size that puts it at the same spot for both ---
    group_of = list(range(len(boards)))     # union-find: boards of the same TV get the same root

    def root(i: int) -> int:
        """Return the first board of the group of board i."""
        while group_of[i] != i:
            i = group_of[i]
        return i

    size_votes = defaultdict(list)          # root -> size index of each linked pair
    for i, j in combinations(range(len(boards)), 2):
        if boards[i].camera != boards[j].camera:
            gaps = np.linalg.norm(centers[i] - centers[j], axis=1) / np.maximum(distances[i], distances[j])
            if gaps.min() < SAME_BOARD:
                group_of[root(j)] = root(i)
                size_votes[(i, j)].append(int(gaps.argmin()))

    groups = defaultdict(list)
    for i in range(len(boards)):
        groups[root(i)].append(i)
    named = list(others)
    by_size = defaultdict(list)             # size index -> groups
    for members in groups.values():
        votes = [k for (i, j), ks in size_votes.items() if i in members for k in ks]
        if not votes:
            log.warning("%s: a checkerboard that no other camera confirms is not used", boards[members[0]].camera)
            continue
        by_size[max(set(votes), key=votes.count)].append(members)

    for k, size in enumerate(sizes):
        screens = [tv for tv in config.tvs if np.isclose(square_size_mm(config, tv), size)]
        found = sorted(by_size[k], key=lambda g: np.mean(centers[g, k, 0]), reverse=config.tv_x_order == "decreasing")
        if len(found) != len(screens) and (len(screens) > 1 or len(found) > 1):
            log.warning(
                "%d checkerboards with %.1f mm squares are found for %d TVs: it can't be told which TV is which. "
                "Show ChArUco or AprilTag", len(found), size, len(screens),
            )
            continue
        for tv, members in zip(screens, found):
            named += [replace(boards[i], target=tv.name) for i in members]
    return named


def _log_fits(
    targets: dict[str, Target],
    fits: dict[str, TargetFit],
    sightings: list[Sighting],
    cameras: dict[str, RigCamera],
) -> None:
    """Print a table: where each target is, how many cameras see it and how well they agree."""
    width = max(len(name) for name in fits)
    log.info("%-*s  cameras  points  error px      x mm      y mm      z mm", width, "")
    for name, fit in fits.items():
        nb_points = sum(len(s.point_ids) for s in sightings if s.target == name and s.camera in fit.cameras)
        error = np.median([fit.errors_px[c] for c in fit.cameras])
        center = transform_points(fit.pose, targets[name].points.mean(axis=0, keepdims=True))[0]
        log.info("%-*s  %7d  %6d  %8.2f  %8.0f  %8.0f  %8.0f", width, name, len(fit.cameras), nb_points, error, *center)
        for camera in fit.left_out:
            log.warning("%s: %s is %.1f px off, it was left out", name, camera, fit.errors_px[camera])


def _tv_node(config: SceneConfig, name: str, fit: TargetFit) -> dict[str, Any]:
    """Return the entry of a TV in the scene files (same keys as the TV entries of the Gaze demo setup)."""
    tv = next(tv for tv in config.tvs if tv.name == name)
    return {
        "width_px": tv.width_px,
        "height_px": tv.height_px,
        "width_mm": tv.width_mm,
        "height_mm": tv.height_mm,
        "square_size_mm": _round_number(square_size_mm(config, tv)),
        "num_square_width": config.num_square_width,
        "num_square_height": config.num_square_height,
        "camera_pose_matrix": fit.pose,
    }


def _marker_node(config: SceneConfig, name: str, fit: TargetFit) -> dict[str, Any]:
    """Return the entry of a wall marker in the scene file."""
    markers = marker_config(config, name)
    return {
        "dictionary": markers.dictionary,
        "id": int(name.rsplit("_", 1)[1]),
        "size_mm": markers.size_mm,
        "camera_pose_matrix": fit.pose,
    }


def _round_number(value: float) -> float | int:
    """Return an integer if the value is a whole number, so 90.0 is written as 90."""
    return int(round(value)) if np.isclose(value, round(value)) else value


def _write_with_comments(path: Path, content: dict[str, Any], comments: dict[str, str]) -> None:
    """Write a YAML file and add a comment after the key of each TV and marker: "tv_1: # small TV ..."."""
    write_yaml(path, content)
    text = path.read_text(encoding="utf-8")
    for name, comment in comments.items():
        if comment:
            text = re.sub(rf"^{re.escape(name)}:$", f"{name}: # {comment}", text, flags=re.MULTILINE)
    path.write_text(text, encoding="utf-8")
