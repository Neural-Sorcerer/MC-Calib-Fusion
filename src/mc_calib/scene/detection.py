"""
Detection
=========

Finds the TV boards and the wall markers in a capture: one folder per camera, several images of the same still scene.
Each point is the median over the images, a point found in only one of several images is not used.
"""
from __future__ import annotations

# === Standard Libraries ===
import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

# === Third-Party Libraries ===
import cv2
import numpy as np

# === Local ===
from mc_calib.errors import CalibrationError
from mc_calib.files.image_files import IMAGE_EXTENSIONS, NB_THREADS
from mc_calib.scene.config import APRILTAG, CHARUCO, CHECKERBOARD, SceneConfig, get_dictionary
from mc_calib.scene.rig import RigCamera
from mc_calib.scene.targets import charuco_board, marker_name
from mc_calib.steps.step_1_detect_boards import OPENCV_CORNER_SHIFT


__all__ = ["CHECKERBOARD_TARGET", "Sighting", "detect_scene", "pick_images"]

log = logging.getLogger(__name__)

CHECKERBOARD_TARGET = ""    # target of a checkerboard before it is known which TV shows it
MIN_TV_POINTS = 8           # a TV with fewer points in an image is not used
MIN_FRAMES = 2              # a point must be found in this many images (or in all of them, if there are fewer)
CHECKERBOARD_FLAGS = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
# Tried in turn until a board is found: (image variant, scale). Half size finds big or blurred boards, "normalized"
# (histogram equalized) and CLAHE (local contrast) dim ones, max of the channels colored ones
CHECKERBOARD_SEARCH = [("gray", 1), ("gray", 0.5), ("clahe", 0.5), ("max", 0.5), ("normalized", 1)]
MARKER_GROUP_WIDTH = 14     # log: width of the group column under each camera, fits "apriltag_36h11"


@dataclass
class Sighting:
    """One target seen by one camera."""

    camera: str
    target: str                 # name of the TV or marker, CHECKERBOARD_TARGET if not known yet
    point_ids: np.ndarray       # (N,) rows of Target.points
    pixels: np.ndarray          # (N, 2) median over the images
    nb_frames: int              # in how many images it was found


def detect_scene(config: SceneConfig, cameras: dict[str, RigCamera], capture_path: Path) -> list[Sighting]:
    """
    Find the TVs and the wall markers in the images of all cameras.

    Args:
        config: Scene config
        cameras: Calibrated cameras, the image folders have their names
        capture_path: Folder with one image folder per camera

    Returns:
        All sightings of all cameras

    Raises:
        CalibrationError: If no camera has images, or an image has another size than in the calibration
    """
    if not capture_path.is_dir():
        raise CalibrationError(f"Capture folder doesn't exist: {capture_path}")
    jobs = {name: pick_images(capture_path / name, config.max_frames) for name in cameras}
    missing = [name for name, images in jobs.items() if not images]
    if len(missing) == len(jobs):
        raise CalibrationError(f"No images in {capture_path} for any camera of the calibration")
    if missing:
        log.warning("No images for %s", ", ".join(missing))

    def detect_camera(name: str) -> list[Sighting]:
        """All sightings of one camera."""
        return _detect_in_camera(config, cameras[name], jobs[name])

    names = [name for name in cameras if jobs[name]]
    with ThreadPoolExecutor(NB_THREADS) as pool:
        results = dict(zip(names, pool.map(detect_camera, names)))

    width = max(len(name) for name in names)
    for name, sightings in results.items():
        branches = _found_tree(sightings)
        log.info("%-*s  %2d images%s", width, name, len(jobs[name]), "" if branches else ": nothing")
        for i, (group, items) in enumerate(branches):
            log.info("  %s %-*s %s", "└─" if i == len(branches) - 1 else "├─", MARKER_GROUP_WIDTH, group, items)
    return [sighting for sightings in results.values() for sighting in sightings]


def _found_tree(sightings: list[Sighting]) -> list[tuple[str, str]]:
    """Group the found targets of one camera for the log: TVs first, then the ids of each marker dictionary."""
    tvs, checkerboards, markers = [], 0, defaultdict(list)
    for sighting in sightings:
        if sighting.target == CHECKERBOARD_TARGET:
            checkerboards += 1
        elif sighting.target.startswith("marker_"):
            group, marker_id = sighting.target[len("marker_"):].rsplit("_", 1)
            markers[group].append(int(marker_id))
        else:
            tvs.append(sighting.target)
    branches = [("TVs", ", ".join(sorted(tvs)))] if tvs else []
    if checkerboards:
        branches.append(("checkerboards", str(checkerboards)))
    branches += [(group, " ".join(map(str, sorted(ids)))) for group, ids in sorted(markers.items())]
    return branches


def pick_images(folder: Path, max_frames: int) -> list[Path]:
    """Return up to max_frames images of a folder, spread over all of them."""
    if not folder.is_dir():
        return []
    images = sorted(path for path in folder.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
    chosen = np.unique(np.linspace(0, len(images) - 1, min(max_frames, len(images))).round().astype(int))
    return [images[i] for i in chosen] if images else []


def _detect_in_camera(config: SceneConfig, rig_camera: RigCamera, images: list[Path]) -> list[Sighting]:
    """Detect in all images of one camera and take the median of each point."""
    points = defaultdict(lambda: defaultdict(list))     # target -> point id -> pixels in the images
    checkerboards: list[list[np.ndarray]] = []          # one list of images per board
    for path in images:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR if config.tv_pattern == CHECKERBOARD else cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise CalibrationError(f"Could not read the image {path}")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        if gray.shape[::-1] != tuple(rig_camera.camera.image_size):
            raise CalibrationError(
                f"{path} is {gray.shape[1]}x{gray.shape[0]}, the calibration of {rig_camera.name} is "
                f"{rig_camera.camera.image_size[0]}x{rig_camera.camera.image_size[1]}"
            )

        for target, point_ids, pixels in _detect_targets(config, gray):
            for point_id, pixel in zip(point_ids, pixels):
                points[target][point_id].append(pixel)
        if config.tv_pattern == CHECKERBOARD:
            for board in _find_checkerboards(config, image, len(config.tvs)):
                _add_to_cluster(checkerboards, board)

    # --- Median over the images, a point must be found in several images ---
    needed = min(MIN_FRAMES, len(images))
    sightings = []
    for target, per_point in points.items():
        point_ids = np.array(sorted(i for i, pixels in per_point.items() if len(pixels) >= needed), dtype=int)
        if len(point_ids) >= 4:
            pixels = np.array([np.median(per_point[i], axis=0) for i in point_ids])
            nb_frames = max(len(per_point[i]) for i in point_ids)
            sightings.append(Sighting(rig_camera.name, target, point_ids, pixels, nb_frames))
    for boards in checkerboards:
        if len(boards) >= needed:
            pixels = np.median(boards, axis=0)
            point_ids = np.arange(len(pixels))
            sightings.append(Sighting(rig_camera.name, CHECKERBOARD_TARGET, point_ids, pixels, len(boards)))
    return sightings


def _detect_targets(config: SceneConfig, gray: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Return (target, point ids, pixels) of the TVs with markers and of the wall markers in one image."""
    found = []

    # --- TVs ---
    if config.tv_pattern == CHARUCO and config.tvs:
        corners, ids, _ = _marker_detector(config.charuco_dictionary).detectMarkers(gray)
        for tv in config.tvs if ids is not None else []:
            board_corners, board_ids, _, _ = cv2.aruco.CharucoDetector(charuco_board(config, tv)).detectBoard(
                gray, markerCorners=corners, markerIds=ids,
            )
            if board_ids is not None and len(board_ids) >= MIN_TV_POINTS:
                found.append((tv.name, board_ids.ravel(), board_corners.reshape(-1, 2) - OPENCV_CORNER_SHIFT))
    elif config.tv_pattern == APRILTAG and config.tvs:
        tv_of_board = {tv.board: tv.name for tv in config.tvs}
        per_tv = defaultdict(list)
        for marker_id, corners in _detect_markers(gray, config.apriltag_dictionary):
            board, tag = divmod(marker_id, config.nb_tv_ids_per_board)
            if board + 1 in tv_of_board:
                per_tv[tv_of_board[board + 1]].append((4 * tag + np.arange(4), corners))
        for name, tags in per_tv.items():
            if 4 * len(tags) >= MIN_TV_POINTS:
                found.append((name, np.concatenate([t[0] for t in tags]), np.concatenate([t[1] for t in tags])))

    # --- Wall markers ---
    for dictionary in sorted({markers.dictionary for markers in config.markers}):
        wanted = {i for markers in config.markers if markers.dictionary == dictionary for i in markers.ids}
        for marker_id, corners in _detect_markers(gray, dictionary):
            if marker_id in wanted:
                found.append((marker_name(dictionary, marker_id), np.arange(4), corners))
    return found


def _marker_detector(dictionary: str) -> cv2.aruco.ArucoDetector:
    """Return a detector tuned for small markers far away, with sub-pixel corners."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.adaptiveThreshWinSizeMin, params.adaptiveThreshWinSizeMax, params.adaptiveThreshWinSizeStep = 3, 43, 10
    params.minMarkerPerimeterRate = 0.008
    params.errorCorrectionRate = 0.3     # fewer wrong ids
    return cv2.aruco.ArucoDetector(get_dictionary(dictionary), params)


def _detect_markers(gray: np.ndarray, dictionary: str) -> list[tuple[int, np.ndarray]]:
    """Return (id, 4 corners) of the markers of one dictionary."""
    corners, ids, _ = _marker_detector(dictionary).detectMarkers(gray)
    if ids is None:
        return []
    return [(int(marker_id), marker_corners.reshape(4, 2).astype(float)) for marker_id, marker_corners in
            zip(ids.ravel(), corners)]


def _find_checkerboards(config: SceneConfig, image: np.ndarray, max_boards: int) -> list[np.ndarray]:
    """
    Find up to max_boards whole checkerboards. A found board is painted over, then the next one is searched.

    One setting does not find every board (dim or colored screens, small or blurred boards), so the variants of
    CHECKERBOARD_SEARCH are tried in turn and the first that finds a board is kept. A board found at half size is
    found again at full size around it: half size is about 3 times less accurate.

    Args:
        config: Scene config
        image: Gray or BGR image (BGR adds the max-of-channels variant, bright for any color of the screen)
        max_boards: How many boards to look for

    Returns:
        (N, 2) inner corners of each board, row by row from the top-left corner of the board
    """
    image, boards = image.copy(), []
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    background = int(np.median(gray))
    for _ in range(max_boards):
        variants = _checkerboard_variants(image)
        corners = None
        for name, scale in CHECKERBOARD_SEARCH:
            if name in variants:
                corners = _find_one_checkerboard(config, variants[name], scale)
            if corners is not None:
                if scale != 1:
                    corners = _refine_checkerboard(config, variants["gray"], corners)
                break
        if corners is None:
            break
        nb_x, nb_y = config.num_square_width - 1, config.num_square_height - 1
        grid = _orient_checkerboard(gray, corners.reshape(nb_y, nb_x, 2))
        boards.append(grid.reshape(-1, 2))

        # Paint the board over up to its edge, not beyond: a TV next to it may start right there
        outline = np.array([grid[0, 0], grid[0, -1], grid[-1, -1], grid[-1, 0]])
        outline += outline - np.array([grid[1, 1], grid[1, -2], grid[-2, -2], grid[-2, 1]])
        cv2.fillConvexPoly(image, outline.round().astype(np.int32), (background,) * 3)
    return boards


def _checkerboard_variants(image: np.ndarray) -> dict[str, np.ndarray]:
    """Return the one-channel images the checkerboard is searched in."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    variants = {
        "gray": gray,
        "normalized": cv2.equalizeHist(gray),       # the same as CALIB_CB_NORMALIZE_IMAGE
        "clahe": cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray),
    }
    if image.ndim == 3:
        variants["max"] = np.max(image, axis=2)
    return variants


def _find_one_checkerboard(config: SceneConfig, image: np.ndarray, scale: float) -> np.ndarray | None:
    """Return the (N, 2) inner corners of one whole board in full-size pixels, in the order of OpenCV, or None."""
    if scale != 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    nb_x, nb_y = config.num_square_width - 1, config.num_square_height - 1
    is_found, corners = cv2.findChessboardCornersSB(image, (nb_x, nb_y), flags=CHECKERBOARD_FLAGS)
    if not is_found:
        return None
    return (corners.reshape(-1, 2).astype(float) + 0.5) / scale - 0.5    # pixel centers move when resizing


def _refine_checkerboard(config: SceneConfig, gray: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Find a board again at full size in a crop around its corners; keep the corners if it is not found there."""
    nb_x, nb_y = config.num_square_width - 1, config.num_square_height - 1
    square = float(np.median(np.linalg.norm(np.diff(corners.reshape(nb_y, nb_x, 2), axis=1), axis=2)))
    x0, y0 = np.maximum(corners.min(axis=0).astype(int) - int(2 * square), 0)
    x1, y1 = corners.max(axis=0).astype(int) + int(2 * square)
    found = _find_one_checkerboard(config, gray[y0:y1, x0:x1], 1)
    if found is None:
        return corners
    found += [x0, y0]
    nearest = np.linalg.norm(corners[:, None] - found[None], axis=2).argmin(axis=1)
    is_same = len(set(nearest.tolist())) == len(corners) and np.median(
        np.linalg.norm(found[nearest] - corners, axis=1)) < square / 4
    return found[nearest] if is_same else corners


def _orient_checkerboard(gray: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """
    Order the corners from the top-left corner of the board, whatever the order of OpenCV.

    The board is seen from the front, so x (along a row) turns clockwise to y (along a column) in the image.
    The top-left square is white (as checker.py), so the second square on the diagonal is white too.
    """
    x_axis, y_axis = grid[0, -1] - grid[0, 0], grid[-1, 0] - grid[0, 0]
    if x_axis[0] * y_axis[1] - x_axis[1] * y_axis[0] < 0:
        grid = grid[:, ::-1]
    white = cv2.getRectSubPix(gray, (5, 5), tuple(grid[:2, :2].reshape(-1, 2).mean(axis=0))).mean()
    black = cv2.getRectSubPix(gray, (5, 5), tuple(grid[:2, 1:3].reshape(-1, 2).mean(axis=0))).mean()
    return grid if white > black else grid[::-1, ::-1]


def _add_to_cluster(clusters: list[list[np.ndarray]], board: np.ndarray) -> None:
    """Add a board to the images of the same board (same place in the image), or start a new cluster."""
    spacing = np.median(np.linalg.norm(np.diff(board, axis=0), axis=1))
    for cluster in clusters:
        if np.linalg.norm(cluster[0] - board, axis=1).max() < spacing / 2:
            cluster.append(board)
            return
    clusters.append([board])
