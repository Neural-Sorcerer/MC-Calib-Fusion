"""
Scene Images
============

Draws the TVs and the wall markers on the images of the capture, to check the scene map by eye: the detected points,
the same points projected from the found pose, the outline, the axes of the pose and a label.
"""
from __future__ import annotations

# === Standard Libraries ===
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# === Third-Party Libraries ===
import cv2
import numpy as np

# === Local ===
from mc_calib.files.image_files import NB_THREADS
from mc_calib.files.result_images import GREEN, RED
from mc_calib.geometry.poses import transform_points
from mc_calib.scene.config import SceneConfig
from mc_calib.scene.detection import Sighting, pick_images
from mc_calib.scene.fitting import TargetFit
from mc_calib.scene.rig import RigCamera
from mc_calib.scene.targets import TV, UNIT_SQUARE, Target, board_layout, square_size_mm


__all__ = ["save_scene_images"]

# Colors are BGR
OUTLINE = (0, 255, 255)                                         # yellow: screen or marker
LEFT_OUT = (0, 140, 255)                                        # orange: camera not used for the pose
AXES = {"X": (0, 0, 255), "Y": (0, 255, 0), "Z": (255, 0, 0)}
TEXT_BACKGROUND = (0, 0, 0)
NB_EDGE_SAMPLES = 20        # points per edge of an outline, the edges are curved in fisheye images
# full color resolution: with the default 4:2:0 the small red and green points are smeared
JPEG_PARAMS = [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
AXIS_SQUARES = 3            # length of the axes of a TV in squares (markers: one side)
DEBUG_FOLDER_NAME = "debug"     # the first image of every camera in one folder, to look through them fast


def save_scene_images(
    config: SceneConfig,
    cameras: dict[str, RigCamera],
    capture_path: Path,
    targets: dict[str, Target],
    fits: dict[str, TargetFit],
    sightings: list[Sighting],
    folder: Path,
) -> None:
    """
    Save the images of the capture with every located target drawn on them, one folder per camera.

    The first image of each camera is also saved as debug/<camera>.jpg.

    Args:
        config: Scene config
        cameras: Calibrated cameras
        capture_path: Folder with one image folder per camera
        targets: All targets by name
        fits: Poses of the located targets
        sightings: What each camera detected, the checkerboards already named
        folder: Output folder
    """
    seen = defaultdict(list)
    for sighting in sightings:
        if sighting.target in fits:
            seen[sighting.camera].append(sighting)
    outlines = {name: _outline(config, target) for name, target in targets.items() if name in fits}

    def draw_camera(name: str) -> None:
        """Draw and save all images of one camera."""
        (folder / name).mkdir(parents=True, exist_ok=True)
        for i, path in enumerate(pick_images(capture_path / name, config.max_frames)):
            image = cv2.imread(str(path))
            if image is None:
                continue
            scale = max(1, image.shape[1] // 960)
            for sighting in seen[name]:
                _draw_target(image, cameras[name], targets[sighting.target], fits[sighting.target], sighting,
                             outlines[sighting.target], scale)
            cv2.imwrite(str(folder / name / f"{path.stem}.jpg"), image, JPEG_PARAMS)
            if i == 0:
                cv2.imwrite(str(folder / DEBUG_FOLDER_NAME / f"{name}.jpg"), image, JPEG_PARAMS)

    (folder / DEBUG_FOLDER_NAME).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(NB_THREADS) as pool:
        list(pool.map(draw_camera, [name for name in cameras if seen[name]]))


def _outline(config: SceneConfig, target: Target) -> tuple[np.ndarray, float]:
    """Return the corners of the screen or of the marker in its own coordinates, and the length of its axes (mm)."""
    if target.kind != TV:
        size = float(np.linalg.norm(target.points[1] - target.points[0]))
        return target.points, size
    tv = next(tv for tv in config.tvs if tv.name == target.name)
    _, margin_x, margin_y = board_layout(config, tv)
    left, top = -margin_x * tv.mm_per_px, -margin_y * tv.mm_per_px
    corners = np.array([[left, top, 0], [left + tv.width_mm, top, 0],
                        [left + tv.width_mm, top + tv.height_mm, 0], [left, top + tv.height_mm, 0]])
    return corners, AXIS_SQUARES * square_size_mm(config, tv)


def _draw_target(
    image: np.ndarray,
    rig_camera: RigCamera,
    target: Target,
    fit: TargetFit,
    sighting: Sighting,
    outline: tuple[np.ndarray, float],
    scale: int,
) -> None:
    """Draw one target seen by one camera."""
    corners, axis_mm = outline
    radius = 2 * scale                  # 6 px on 2880 px wide images, sharp: no antialiasing
    is_left_out = sighting.camera in fit.left_out

    # --- Outline, edges sampled so they bend like the lens ---
    steps = np.linspace(0, 1, NB_EDGE_SAMPLES, endpoint=False)[:, None]
    edges = np.vstack([a + steps * (b - a) for a, b in zip(corners, np.roll(corners, -1, axis=0))])
    outline_px, is_front = rig_camera.project(transform_points(fit.pose, edges))
    if is_front.all():
        color = LEFT_OUT if is_left_out else OUTLINE
        thickness = max(1, 2 * scale // 3)     # 2 px on 2880 px wide images
        cv2.polylines(image, [outline_px.round().astype(np.int32)], True, color, thickness, cv2.LINE_AA)
    else:
        outline_px = sighting.pixels

    # --- Detected (green) and projected (red) points ---
    projected, is_front = rig_camera.project(transform_points(fit.pose, target.points[sighting.point_ids]))
    for pixels, color in ((projected[is_front], RED), (sighting.pixels, GREEN)):
        for x, y in pixels.round().astype(int).tolist():
            cv2.circle(image, (x, y), radius, color, cv2.FILLED)

    # --- Axes of the pose, from the origin of the target ---
    origin = target.points.mean(axis=0) if target.kind != TV else np.zeros(3)
    ends = np.vstack([origin, origin + np.eye(3) * axis_mm])
    pixels, is_front = rig_camera.project(transform_points(fit.pose, ends))
    if is_front.all():
        start = tuple(pixels[0].round().astype(int))
        # Z first, X and Y over it: Z goes into the screen or the wall, behind them
        for axis in (2, 0, 1):
            end, color = pixels[1 + axis], list(AXES.values())[axis]
            cv2.arrowedLine(image, start, tuple(end.round().astype(int)), color, 2 * scale, cv2.LINE_AA, 0, 0.15)

    # --- Label of a TV under the screen: name and error, or why the camera was not used ---
    if target.kind != TV:
        return
    error = fit.errors_px[sighting.camera]
    if is_left_out:
        text, color = f"{target.name}  {error:.1f} px, left out", LEFT_OUT
    else:
        text, color = f"{target.name}  {error:.1f} px", (255, 255, 255)
    position = (int(outline_px[:, 0].mean()) - 80 * scale, int(outline_px[:, 1].max()) + 25 * scale)
    _put_label(image, text, position, color, scale)


def _put_label(image: np.ndarray, text: str, position: tuple[int, int], color: tuple[int, int, int], scale: int) -> None:
    """Write text on a dark box, so it can be read on any background."""
    font, size, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, max(1, scale)
    (width, height), baseline = cv2.getTextSize(text, font, size, thickness)
    x, y = position
    cv2.rectangle(image, (x - 2, y - height - 4), (x + width + 2, y + baseline), TEXT_BACKGROUND, cv2.FILLED)
    cv2.putText(image, text, (x, y), font, size, color, thickness, cv2.LINE_AA)
