"""
Health Check
============

Checks that the cameras did not move since the scene map was made. The TVs and the wall markers are where the map
says, so each camera must see them where the map projects them. The error is an angle, given as the shift it causes
on a point at `at_distance_mm` (the same for a fisheye and a narrow camera).

A camera is judged by its worst place (a TV, a sheet of markers): a camera that turned, or whose lens calibration is
wrong in a part of the image, can still look right elsewhere. A target that moved (a TV pushed) is off in the cameras
that are fine elsewhere: it is reported and not held against the cameras.
"""
from __future__ import annotations

# === Standard Libraries ===
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

# === Third-Party Libraries ===
import numpy as np

# === Local ===
from mc_calib.console import RESULT, TITLE
from mc_calib.errors import CalibrationError
from mc_calib.geometry.poses import transform_points
from mc_calib.scene.config import CHECKERBOARD, SceneConfig
from mc_calib.scene.detection import CHECKERBOARD_TARGET, Sighting, detect_scene
from mc_calib.scene.fitting import reprojection_errors
from mc_calib.scene.rig import RigCamera, load_rig
from mc_calib.scene.targets import TV, Target, all_targets, marker_config


__all__ = ["FAIL", "NOT_CHECKED", "OK", "WARN", "check_scene", "exit_code"]

log = logging.getLogger(__name__)

OK, WARN, FAIL, NOT_CHECKED = "OK", "WARN", "FAIL", "NOT CHECKED"
EXIT_CODES = {OK: 0, WARN: 1, NOT_CHECKED: 1, FAIL: 2}


@dataclass(frozen=True)
class Error:
    """How far one camera sees one target from where the map says."""

    camera: str
    target: str
    place: str          # the TV, or the place of the marker sheet
    is_tv: bool
    mm: float           # shift at the check distance
    px: float


def check_scene(config: SceneConfig, capture_path: Path, map_path: Path) -> dict[str, str]:
    """
    Check every camera against the scene map.

    Args:
        config: Scene config
        capture_path: Folder with one image folder per camera, 1-3 images each are enough
        map_path: calibrated_cameras_data_with_TVs_markers.yml written by `map`

    Returns:
        Status of each camera: OK, WARN, FAIL or NOT_CHECKED

    Raises:
        CalibrationError: If the map has no target of the config
    """
    cameras, content = load_rig(map_path)
    targets = {name: t for name, t in all_targets(config).items() if name in content}
    poses = {name: np.asarray(content[name]["camera_pose_matrix"], dtype=float) for name in targets}
    if not targets:
        raise CalibrationError(f"{map_path} has no TV or marker of the scene config, make it with `map` first")

    log.log(TITLE, "Detecting the TVs and the wall markers in %s", capture_path)
    sightings = detect_scene(config, cameras, capture_path)
    if config.tv_pattern == CHECKERBOARD:
        sightings = _identify_by_map(sightings, targets, poses, cameras)

    # --- Error of each camera on each target ---
    errors = []
    for s in sightings:
        if s.target in targets:
            rig_camera = cameras[s.camera]
            points = transform_points(poses[s.target], targets[s.target].points[s.point_ids])
            expected = transform_points(rig_camera.camera_from_ref, points)
            expected /= np.linalg.norm(expected, axis=1, keepdims=True)
            angles = 2 * np.arcsin(np.clip(np.linalg.norm(rig_camera.rays(s.pixels) - expected, axis=1) / 2, 0, 1))
            px = np.median(reprojection_errors(poses[s.target], targets[s.target].points, s, rig_camera))
            is_tv = targets[s.target].kind == TV
            place = s.target if is_tv else marker_config(config, s.target).place
            mm = float(np.median(angles) * config.at_distance_mm)
            errors.append(Error(s.camera, s.target, place, is_tv, mm, float(px)))

    # --- Targets that moved: off in most of the cameras that are fine on their other targets ---
    moved = []
    for target in sorted({e.target for e in errors}):
        judges = []
        for e in errors:
            others = [x for x in errors if x.camera == e.camera and x.target != target]
            if e.target == target and others and _camera_error(others)[0] <= config.warn_mm:
                judges.append(e)
        if len(judges) >= 2 and sum(e.mm > config.warn_mm for e in judges) > len(judges) / 2:
            moved.append(target)

    log.log(TITLE, "Health of the cameras (error at %.1f m)", config.at_distance_mm / 1000)
    statuses = _log_cameras(config, cameras, errors, moved)
    for target in moved:
        shift = np.median([e.mm for e in errors if e.target == target])
        log.warning("%s seems to have moved (%.0f mm at %.1f m in most cameras), it is not used for the check. "
                    "If it was moved on purpose, run `map` again", target, shift, config.at_distance_mm / 1000)

    worst = max(statuses.values(), key=lambda status: EXIT_CODES[status])
    unchecked = [name for name, status in statuses.items() if status == NOT_CHECKED]
    log.log(RESULT, "Result: %s, %d of %d cameras checked", worst if worst != NOT_CHECKED else WARN,
            len(statuses) - len(unchecked), len(statuses))
    return statuses


def exit_code(statuses: dict[str, str]) -> int:
    """Return 0 if all cameras are OK, 1 for a warning or a camera not checked, 2 if a camera failed."""
    return max(EXIT_CODES[status] for status in statuses.values())


def _identify_by_map(
    sightings: list[Sighting],
    targets: dict[str, Target],
    poses: dict[str, np.ndarray],
    cameras: dict[str, RigCamera],
) -> list[Sighting]:
    """Give each checkerboard the name of the mapped TV that projects nearest to it."""
    named = [s for s in sightings if s.target != CHECKERBOARD_TARGET]
    tvs = [name for name, target in targets.items() if target.kind == TV]
    for s in sightings:
        if s.target == CHECKERBOARD_TARGET and tvs:
            nearest = min(tvs, key=lambda tv: np.median(
                reprojection_errors(poses[tv], targets[tv].points, s, cameras[s.camera])
            ))
            named.append(Sighting(s.camera, nearest, s.point_ids, s.pixels, s.nb_frames))
    return named


def _camera_error(errors: list[Error]) -> tuple[float, float, str]:
    """
    Return the error of one camera (mm, px) and its worst place: the median inside each place, then the largest.

    A place with a single marker counts only when there is no other place: one misread corner would decide.
    """
    by_place = defaultdict(list)
    for e in errors:
        by_place[e.place].append(e)
    solid = {place: v for place, v in by_place.items() if len(v) >= 2 or v[0].is_tv} or by_place
    worst = max(solid, key=lambda place: np.median([e.mm for e in solid[place]]))
    return float(np.median([e.mm for e in solid[worst]])), float(np.median([e.px for e in solid[worst]])), worst


def _log_cameras(
    config: SceneConfig,
    cameras: dict[str, RigCamera],
    errors: list[Error],
    moved: list[str],
) -> dict[str, str]:
    """Print the status of each camera and return it by camera name."""
    width = max(len(name) for name in cameras)
    log.info("%-*s  status        targets  error mm  error px  worst place", width, "")
    statuses = {}
    for name in cameras:
        mine = [e for e in errors if e.camera == name and e.target not in moved]
        if not mine:
            statuses[name] = NOT_CHECKED
            log.info("%-*s  %-12s  sees no mapped target", width, name, NOT_CHECKED)
            continue

        mm, px, place = _camera_error(mine)
        statuses[name] = OK if mm <= config.warn_mm else WARN if mm <= config.fail_mm else FAIL
        log.info("%-*s  %-12s  %7d  %8.1f  %8.2f  %s", width, name, statuses[name], len(mine), mm, px, place)
    return statuses
