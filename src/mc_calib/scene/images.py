"""
Scene Images
============

Draws the TVs and the wall markers on the images of the capture, to check the scene map by eye: the detected points,
all points projected from the found pose, the outline, the axes of the pose and a label. A target that the camera did
not detect is drawn too, from the pose that the other cameras give.
"""
from __future__ import annotations

# === Standard Libraries ===
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# === Third-Party Libraries ===
import cv2
import numpy as np

# === Local ===
from mc_calib.files.image_files import NB_THREADS
from mc_calib.files.result_images import GREEN, RED
from mc_calib.geometry.poses import invert_pose, transform_points
from mc_calib.scene.config import SceneConfig
from mc_calib.scene.detection import Sighting, pick_images
from mc_calib.scene.fitting import TargetFit
from mc_calib.scene.rig import RigCamera
from mc_calib.scene.targets import TV, Target


__all__ = ["save_scene_images"]

# Colors are BGR
OUTLINE = (0, 255, 255)                                         # yellow: screen or marker
LEFT_OUT = (0, 140, 255)                                        # orange: camera not used for the pose
NOT_DETECTED = (255, 255, 0)                                    # cyan: only projected, the camera did not detect it
AXES = {"X": (0, 0, 255), "Y": (0, 255, 0), "Z": (255, 0, 0)}
TEXT_BACKGROUND = (0, 0, 0)
NB_EDGE_SAMPLES = 20        # points per edge of an outline, the edges are curved in fisheye images
MIN_LENS_SCALE = 0.5        # pixels per degree compared to the image center. Far from the center, where the calibration
                            # had no points, a lens model can shrink and then fold: points there are not drawn
# full color resolution: with the default 4:2:0 the small red and green points are smeared
JPEG_PARAMS = [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
AXIS_SHARE = 1 / 3          # length of the axes of a TV as a share of the screen height (markers: one side)
DEBUG_FOLDER_NAME = "z_debug"   # the first image of every camera in one folder, z_ puts it after the cameras


def save_scene_images(
    config: SceneConfig,
    cameras: dict[str, RigCamera],
    capture_path: Path,
    targets: dict[str, Target],
    fits: dict[str, TargetFit],
    sightings: list[Sighting],
    folder: Path,
    flags: dict[str, tuple[str, tuple[int, int, int]]] | None = None,
) -> None:
    """
    Save the images of the capture with every located target in view drawn on them, one folder per camera.

    The first image of each camera is also saved as z_debug/<camera>.jpg.

    Args:
        config: Scene config
        cameras: Calibrated cameras
        capture_path: Folder with one image folder per camera
        targets: All targets by name
        fits: Poses of the located targets
        sightings: What each camera detected, the checkerboards already named
        folder: Output folder
        flags: Text and color (BGR) of the frame around the images of each camera. None: no frame
    """
    seen = {(sighting.camera, sighting.target): sighting for sighting in sightings}
    outlines = {name: _outline(config, target) for name, target in targets.items() if name in fits}

    def draw_camera(name: str) -> None:
        """Draw and save all images of one camera."""
        paths = pick_images(capture_path / name, config.max_frames)
        in_view = [target for target in fits if (name, target) in seen or
                   _is_in_view(cameras[name], fits[target].pose, targets[target].points)]
        if not paths or not in_view:
            return
        in_view.sort(key=lambda target: (name, target) in seen)     # the detected ones over the others
        (folder / name).mkdir(parents=True, exist_ok=True)
        for i, path in enumerate(paths):
            image = cv2.imread(str(path))
            if image is None:
                continue
            scale = max(1, image.shape[1] // 960)
            for target in in_view:
                _draw_target(image, cameras[name], targets[target], fits[target], seen.get((name, target)),
                             outlines[target], scale)
            if flags is not None:
                image = _add_flag(image, *flags[name], scale)
            cv2.imwrite(str(folder / name / f"{path.stem}.jpg"), image, JPEG_PARAMS)
            if i == 0:
                cv2.imwrite(str(folder / DEBUG_FOLDER_NAME / f"{name}.jpg"), image, JPEG_PARAMS)

    (folder / DEBUG_FOLDER_NAME).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(NB_THREADS) as pool:
        list(pool.map(draw_camera, cameras))


def _max_angle_deg(rig_camera: RigCamera) -> float:
    """Return the angle from the optical axis up to which the lens model can be trusted (see MIN_LENS_SCALE)."""
    angles = np.arange(0, 89.5, 0.5)
    rays = np.column_stack([np.sin(np.radians(angles)), np.zeros(len(angles)), np.cos(np.radians(angles))])
    pixels = rig_camera.camera.project(rays)
    scale = np.diff(np.linalg.norm(pixels - pixels[0], axis=1))
    is_bad = scale < MIN_LENS_SCALE * scale[0]
    return float(angles[is_bad.argmax()]) if is_bad.any() else float(angles[-1])


def _project(rig_camera: RigCamera, points_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the pixels of points, which of them the lens model can project, and which are also inside the image."""
    pixels, is_seen = rig_camera.project(points_ref)
    points = transform_points(rig_camera.camera_from_ref, points_ref)
    is_seen &= points[:, 2] > np.cos(np.radians(_max_angle_deg(rig_camera))) * np.linalg.norm(points, axis=1)
    is_inside = is_seen.copy()
    is_inside[is_seen] = np.all((pixels[is_seen] >= 0) & (pixels[is_seen] < rig_camera.camera.image_size), axis=1)
    return pixels, is_seen, is_inside


def _is_in_view(rig_camera: RigCamera, pose: np.ndarray, points: np.ndarray) -> bool:
    """Return whether the camera is in front of a target and has points of it inside the image."""
    if transform_points(invert_pose(pose), rig_camera.center[None])[0, 2] >= 0:
        return False    # behind the screen or the wall: z goes into them
    return bool(_project(rig_camera, transform_points(pose, points))[2].any())


def _outline(config: SceneConfig, target: Target) -> tuple[np.ndarray, float]:
    """Return the corners of the screen or of the marker in its own coordinates, and the length of its axes (mm)."""
    if target.kind != TV:
        size = float(np.linalg.norm(target.points[1] - target.points[0]))
        return target.points, size
    tv = next(tv for tv in config.tvs if tv.name == target.name)
    corners = np.array([[0, 0, 0], [tv.width_mm, 0, 0], [tv.width_mm, tv.height_mm, 0], [0, tv.height_mm, 0]])
    return corners, AXIS_SHARE * tv.height_mm


def _draw_target(
    image: np.ndarray,
    rig_camera: RigCamera,
    target: Target,
    fit: TargetFit,
    sighting: Sighting | None,
    outline: tuple[np.ndarray, float],
    scale: int,
) -> None:
    """Draw one target on an image of one camera; sighting is None if this camera did not detect it."""
    corners, axis_mm = outline
    radius = 2 * scale                  # 6 px on 2880 px wide images, sharp: no antialiasing
    if sighting is None:
        color, status = NOT_DETECTED, "not detected"
    elif sighting.camera in fit.left_out:
        color, status = LEFT_OUT, f"{fit.errors_px[sighting.camera]:.1f} px, left out"
    else:
        color, status = OUTLINE, f"{fit.errors_px[sighting.camera]:.1f} px"

    # --- Outline, edges sampled so they bend like the lens ---
    steps = np.linspace(0, 1, NB_EDGE_SAMPLES, endpoint=False)[:, None]
    edges = np.vstack([a + steps * (b - a) for a, b in zip(corners, np.roll(corners, -1, axis=0))])
    outline_px, is_seen, _ = _project(rig_camera, transform_points(fit.pose, edges))
    segments = np.stack([outline_px, np.roll(outline_px, -1, axis=0)], axis=1)[is_seen & np.roll(is_seen, -1)]
    thickness = max(1, 2 * scale // 3)     # 2 px on 2880 px wide images
    cv2.polylines(image, list(segments.round().astype(np.int32)), False, color, thickness, cv2.LINE_AA)

    # --- All points projected from the pose (red), the detected ones over them (green) ---
    projected, _, is_inside = _project(rig_camera, transform_points(fit.pose, target.points))
    detected = sighting.pixels if sighting is not None else np.empty((0, 2))
    for pixels, point_color in ((projected[is_inside], RED), (detected, GREEN)):
        for x, y in pixels.round().astype(int).tolist():
            cv2.circle(image, (x, y), radius, point_color, cv2.FILLED)

    # --- Axes of the pose, from the origin of the target ---
    origin = target.points.mean(axis=0) if target.kind != TV else np.zeros(3)
    ends = np.vstack([origin, origin + np.eye(3) * axis_mm])
    pixels, is_seen, _ = _project(rig_camera, transform_points(fit.pose, ends))
    if is_seen.all():
        start = tuple(pixels[0].round().astype(int))
        # Z first, X and Y over it: Z goes into the screen or the wall, behind them
        for axis in (2, 0, 1):
            end, axis_color = pixels[1 + axis], list(AXES.values())[axis]
            cv2.arrowedLine(image, start, tuple(end.round().astype(int)), axis_color, 2 * scale, cv2.LINE_AA, 0, 0.15)

    # --- Label of a TV under its visible part: name and error, or why the camera was not used ---
    visible = np.vstack([projected[is_inside], detected])
    if target.kind == TV and len(visible):
        position = (int(visible[:, 0].mean()) - 80 * scale, int(visible[:, 1].max()) + 50 * scale)
        text_color = (255, 255, 255) if color == OUTLINE else color
        _put_label(image, f"{target.name}  {status}", position, text_color, scale)


def _add_flag(image: np.ndarray, text: str, color: tuple[int, int, int], scale: int) -> np.ndarray:
    """Return the image with a colored frame and a text bar above it, outside of the image to hide nothing."""
    side, top = 8 * scale, 40 * scale
    framed = cv2.copyMakeBorder(image, top, side, side, side, cv2.BORDER_CONSTANT, value=color)
    position = 2 * side, top - 12 * scale
    cv2.putText(framed, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale, (255, 255, 255), 2 * scale, cv2.LINE_AA)
    return framed


def _put_label(
    image: np.ndarray,
    text: str,
    position: tuple[int, int],
    color: tuple[int, int, int],
    scale: int,
) -> None:
    """Write text on a dark box, so it can be read on any background, moved inside the image if needed."""
    font, size, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, max(1, scale)
    (width, height), baseline = cv2.getTextSize(text, font, size, thickness)
    x = min(max(position[0], 2), image.shape[1] - width - 2)
    y = min(max(position[1], height + 4), image.shape[0] - baseline)
    cv2.rectangle(image, (x - 2, y - height - 4), (x + width + 2, y + baseline), TEXT_BACKGROUND, cv2.FILLED)
    cv2.putText(image, text, (x, y), font, size, color, thickness, cv2.LINE_AA)
