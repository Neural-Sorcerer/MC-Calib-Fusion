"""
Validate Calibration
====================

Checks a finished calibration on new images that it has never seen, the board can be different too:

    python python_utils/validate_calibration.py configs/2026_12_01_lab_validation.yml

The cameras are taken from `calibrated_cameras_data.yml` and never change. The board was moved by hand, so its pose is
the only unknown. It is found in 3 ways, and each time the 3D corners are projected to the images:

    all cameras     from all cameras that see the board. The same number as the reprojection error of the calibration
    other cameras   without the checked camera: does it see the board where the others say it is? The main check
    alone           from the checked camera only: shows the intrinsics, the poses of the cameras are not used

All distances have the unit of `square_size` in the config, it must be the same unit as in the calibration.
"""
from __future__ import annotations

# === Standard Libraries ===
import argparse
import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

# === Third-Party Libraries ===
import cv2
import numpy as np

# === Local ===
from mc_calib.config import CalibrationConfig
from mc_calib.console import RESULT, TITLE, setup_console
from mc_calib.errors import CalibrationError
from mc_calib.files.results import save_keypoints
from mc_calib.geometry.poses import transform_points
from mc_calib.models.board import BoardObservation
from mc_calib.models.calibration_data import CalibrationData
from mc_calib.scene.detection import Sighting
from mc_calib.scene.fitting import TargetFit, fit_target, reprojection_errors
from mc_calib.scene.rig import RigCamera, load_rig
from mc_calib.steps.step_1_detect_boards import detect_boards


__all__ = ["validate"]

log = logging.getLogger(__name__)

# One camera measures the distance to the board badly, so it can't judge another camera
MIN_CAMERAS = 2

GREEN, RED = (0, 255, 0), (0, 0, 255)   # BGR
CROP_WIDTH = 1200                       # pixels, the board is cut out and enlarged: the errors are smaller than 1 px


@dataclass
class View:
    """One board in one image, and its errors: one value per corner, empty if it could not be checked."""

    camera: str
    observation: BoardObservation
    sighting: Sighting
    all_px: np.ndarray = field(default_factory=lambda: np.empty(0))
    others_px: np.ndarray = field(default_factory=lambda: np.empty(0))
    others_distance: np.ndarray = field(default_factory=lambda: np.empty(0))    # 3D corner to the ray of the camera
    alone_px: np.ndarray = field(default_factory=lambda: np.empty(0))
    projected: np.ndarray | None = None     # (N, 2) corners projected from the pose found by the other cameras


def validate(config_path: Path) -> dict:
    """
    Check the calibration on new images and save the results to `save_path` of the config.

    Args:
        config_path: Config in the format of the calibration. `cam_params_path` is the calibration to check

    Returns:
        "summary": the main numbers, "cameras": the numbers of each camera, "images": the error of each image.
        A number is None if it could not be measured
    """
    config = CalibrationConfig.load(config_path)
    if config.cam_params_path is None:
        raise CalibrationError("\"cam_params_path\" must be the calibrated_cameras_data.yml to check")
    if config.save_path.resolve() == config.cam_params_path.parent.resolve():
        raise CalibrationError("\"save_path\" is the folder of the calibration, its files would be overwritten")

    data, rig = load_calibrated_cameras(config)
    log.log(TITLE, "Detecting the boards")
    calibrated_sizes = {camera.name: camera.image_size for camera in data.cameras.values()}
    detect_boards(data)
    for camera in data.cameras.values():
        if tuple(camera.image_size) != calibrated_sizes[camera.name]:
            raise CalibrationError(
                f"{camera.name}: the images are {camera.image_size}, but it was calibrated with "
                f"{calibrated_sizes[camera.name]}"
            )
    (config.save_path / "Details").mkdir(parents=True, exist_ok=True)
    save_keypoints(data, config.save_path / "Details" / "detected_keypoints_data.yml")

    log.log(TITLE, "Checking the cameras of %s", config.cam_params_path.resolve())
    views, counts = check_views(data, rig)
    result = summarize(views, counts, list(rig))
    (config.save_path / "validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    log_result(result)

    if config.save_reprojection:
        save_images(views, config.save_path / "Reprojection")
    log.log(RESULT, "Saved to %s", config.save_path.resolve())
    return result


def load_calibrated_cameras(config: CalibrationConfig) -> tuple[CalibrationData, dict[str, RigCamera]]:
    """Return the boards of the config with the calibrated cameras, and the same cameras with their poses."""
    calibrated, _ = load_rig(config.cam_params_path)
    missing = [name for name in config.camera_names if name not in calibrated]
    if missing:
        raise CalibrationError(f"Not in {config.cam_params_path}: {', '.join(missing)}. Remove from \"camera_names\"")
    rig = {name: calibrated[name] for name in config.camera_names}
    data = CalibrationData.from_config(config)
    for camera_id, rig_camera in enumerate(rig.values()):
        rig_camera.camera.camera_id = camera_id
        data.cameras[camera_id] = rig_camera.camera
    return data, rig


# --- Errors ---

def check_views(data: CalibrationData, rig: dict[str, RigCamera]) -> tuple[list[View], dict[str, int]]:
    """
    Find the pose of each board in each frame and measure the errors of all cameras that see it.

    Args:
        data: Boards and detected corners
        rig: Calibrated cameras

    Returns:
        All detected boards with their errors, and how many boards could be checked
    """
    views, by_board = [], defaultdict(list)
    for obs in data.observations:
        name = data.cameras[obs.camera_id].name
        view = View(name, obs, Sighting(name, str(obs.board_id), obs.corner_ids, obs.points_2d, 1))
        views.append(view)
        by_board[obs.frame_id, obs.board_id].append(view)

    counts = {"boards": len(by_board), "one_camera": 0, "cameras_disagree": 0}
    for (frame_id, board_id), seen in sorted(by_board.items()):
        points = data.boards[board_id].points_3d
        for view in seen:
            fit = fit_target(points, [view.sighting], rig, 1)
            if fit is not None:
                view.alone_px = reprojection_errors(fit.pose, points, view.sighting, rig[view.camera])
        if len(seen) < MIN_CAMERAS:
            counts["one_camera"] += 1
            continue

        fit = fit_target(points, [view.sighting for view in seen], rig, MIN_CAMERAS)
        if fit is None:
            counts["cameras_disagree"] += 1
            log.warning("Frame %d: the cameras disagree about the board, no pose: %s",
                        frame_id, ", ".join(view.camera for view in seen))
            continue
        if fit.left_out:
            log.warning("Frame %d: %s disagree with the other cameras", frame_id, ", ".join(fit.left_out))
        for view in seen:
            view.all_px = reprojection_errors(fit.pose, points, view.sighting, rig[view.camera])
            others = fit_target(points, [v.sighting for v in seen if v is not view], rig, MIN_CAMERAS)
            if others is not None:
                compare_with_others(view, others, points, rig[view.camera])
    return views, counts


def compare_with_others(view: View, others: TargetFit, points: np.ndarray, rig_camera: RigCamera) -> None:
    """Write to the view how far it is from the pose that the other cameras found."""
    corners = transform_points(others.pose, points[view.sighting.point_ids])
    view.others_px = reprojection_errors(others.pose, points, view.sighting, rig_camera)
    view.projected = rig_camera.project(corners)[0]
    in_camera = transform_points(rig_camera.camera_from_ref, corners)
    rays = rig_camera.rays(view.sighting.pixels)
    view.others_distance = np.linalg.norm(in_camera - (in_camera * rays).sum(axis=1, keepdims=True) * rays, axis=1)


def summarize(views: list[View], counts: dict[str, int], camera_names: list[str]) -> dict:
    """Compute the numbers for the tables, see `validate`."""
    cameras = {name: numbers_of([view for view in views if view.camera == name]) for name in camera_names}
    images = [
        {
            "camera": view.camera,
            "image": view.observation.image_path.name,
            "all_px": mean_of_images([view.all_px]),
            "others_px": mean_of_images([view.others_px]),
        }
        for view in views
    ]
    return {"summary": {**counts, **numbers_of(views)}, "cameras": cameras, "images": images}


def numbers_of(views: list[View]) -> dict:
    """Return the errors of some images. The means give the same weight to each image, as in the calibration log."""
    others = np.concatenate([view.others_px for view in views]) if views else np.empty(0)
    return {
        "images": len(views),
        "checked_images": sum(len(view.others_px) > 0 for view in views),
        "all_px": mean_of_images([view.all_px for view in views]),
        "others_px": mean_of_images([view.others_px for view in views]),
        "others_px_median": float(np.median(others)) if len(others) else None,
        "others_px_p95": float(np.percentile(others, 95)) if len(others) else None,
        "others_distance": mean_of_images([view.others_distance for view in views]),
        "alone_px": mean_of_images([view.alone_px for view in views]),
    }


def mean_of_images(errors: list[np.ndarray]) -> float | None:
    """Return the mean of the mean errors of the images, None if no image could be checked."""
    means = [np.mean(values) for values in errors if len(values)]
    return float(np.mean(means)) if means else None


# --- Output ---

COLUMNS = [
    # Title, key, format
    ("images", "images", "d"),
    ("checked", "checked_images", "d"),
    ("all, px", "all_px", ".3f"),
    ("others, px", "others_px", ".3f"),
    ("median", "others_px_median", ".3f"),
    ("95 %", "others_px_p95", ".3f"),
    ("others, dist", "others_distance", ".2f"),
    ("alone, px", "alone_px", ".3f"),
]


def log_result(result: dict) -> None:
    """Print the table of the cameras and the worst images."""
    log.log(TITLE, "Errors on the new images")
    rows = {**result["cameras"], "all": result["summary"]}
    width = max(len(name) for name in rows)
    log.info("%s", " " * width + "".join(f"{title:>14}" for title, _, _ in COLUMNS))
    for name, numbers in rows.items():
        cells = ["-" if numbers[key] is None else format(numbers[key], form) for _, key, form in COLUMNS]
        log.info("%s", f"{name:<{width}}" + "".join(f"{cell:>14}" for cell in cells))

    summary = result["summary"]
    log.info("")
    log.info("Boards: %d, seen by one camera only (not checked): %d, no pose because the cameras disagree: %d",
             summary["boards"], summary["one_camera"], summary["cameras_disagree"])
    worst = sorted((i for i in result["images"] if i["others_px"] is not None), key=lambda i: -i["others_px"])[:5]
    log.info("Worst images: %s", ", ".join(f"{i['camera']}/{i['image']} {i['others_px']:.2f} px" for i in worst))


def save_images(views: list[View], folder: Path) -> None:
    """Save each checked board enlarged: detected corners (green circles) and where the other cameras put them (red)."""
    for view in views:
        if view.projected is None:
            continue
        image = cv2.imread(str(view.observation.image_path))
        if image is None:
            continue    # the corners were loaded from a file and the images are not available

        # --- Cut out the board with a margin and enlarge it ---
        detected = view.sighting.pixels
        margin = 0.3 * np.ptp(detected, axis=0).max()
        x0, y0 = np.maximum(detected.min(axis=0) - margin, 0).astype(int)
        x1, y1 = (detected.max(axis=0) + margin).astype(int)
        crop = image[y0:y1, x0:x1]
        scale = CROP_WIDTH / crop.shape[1]
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        for pixels, color, marker in ((detected, GREEN, None), (view.projected, RED, cv2.MARKER_CROSS)):
            # 0.5: the center of a pixel. A corner behind the camera is NaN, a very wrong one is far outside
            in_crop = np.nan_to_num((pixels - (x0, y0) + 0.5) * scale - 0.5, nan=-1e4).clip(-1e4, 1e4)
            for point in np.rint(in_crop).astype(int).tolist():
                if marker is None:
                    cv2.circle(crop, point, 9, color, 2, cv2.LINE_AA)
                else:
                    cv2.drawMarker(crop, point, color, marker, 14, 2, cv2.LINE_AA)
        text = f"{view.camera}  {np.mean(view.others_px):.2f} px  {np.mean(view.others_distance):.1f} (x{scale:.1f})"
        cv2.putText(crop, text, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(crop, text, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)

        obs = view.observation
        path = folder / view.camera / f"{obs.image_path.stem}_board{obs.board_id}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), crop)


def main() -> None:
    """Run the script."""
    parser = argparse.ArgumentParser(description="Check a calibration on new images, the board can be different")
    parser.add_argument("config", type=Path, help="Config of the validation: the new board, images and the calibration")
    args = parser.parse_args()

    setup_console(verbose=False)
    try:
        validate(args.config)
    except CalibrationError as error:
        raise SystemExit(f"ERROR: {error}") from error


if __name__ == "__main__":
    main()
