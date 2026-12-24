"""
Calibration Metrics
===================

Measures how good a calibration is, and compares several calibrations:

    python python_utils/calibration_metrics.py -d path/to/results
    python python_utils/calibration_metrics.py -d results_1 results_2 --keypoints detected_keypoints_data.yml

The main idea: each board corner seen by 2 or more cameras is triangulated to a 3D point with the calibrated cameras.
The real shape of the boards is known, so the 3D points show the real error of the calibration, not only pixels.
They also show if a board is bent, or if boards that must be fixed together moved: the calibration assumes neither.
The charts are drawn by `calibration_charts.py`, only if matplotlib is installed.

All distances have the unit of `square_size` in the config of the calibration.
The script can't notice a wrong `square_size`: then all distances are wrong by the same factor.
"""
from __future__ import annotations

# === Standard Libraries ===
import argparse
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

# === Third-Party Libraries ===
import cv2
import numpy as np

# === Local ===
from mc_calib.errors import CalibrationError
from mc_calib.files.yaml_file import read_yaml
from mc_calib.geometry.poses import invert_pose, make_pose, transform_points
from mc_calib.geometry.projection import project_points
from mc_calib.models.camera import KANNALA, Camera


__all__ = ["evaluate"]

# If all rays to a point are almost parallel, its depth is random. Such points are not used
MIN_RAY_ANGLE_DEG = 3.0

# A smaller piece of a board says little about its shape
MIN_CORNERS_PER_BOARD = 6

# Bent boards and boards that moved, in squares: more than 2 mm for a square of 100 mm gives a warning
MAX_BEND = 0.02
MAX_SHIFT = 0.02
MIN_FRAMES = 5      # fewer frames say little about the boards

# The image is split to 8 x 8 cells to measure which part of it has corners
COVERAGE_GRID = 8


@dataclass
class Rig:
    """Calibrated cameras. The index of a camera is the same in all lists."""

    cameras: list[Camera]
    poses: np.ndarray  # (C, 4, 4) camera_from_rig

    def project(self, camera_ids: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Project 3D points, each one to its own camera.

        Args:
            camera_ids: (N,) index of the camera of each point
            points: (N, 3) points in the rig coordinates

        Returns:
            pixels (N, 2) and their derivatives by the points (N, 2, 3), NaN if a point is behind the camera
        """
        rotations = self.poses[camera_ids, :3, :3]
        in_camera = (rotations @ points[:, :, None])[:, :, 0] + self.poses[camera_ids, :3, 3]
        in_camera[~(in_camera[:, 2] > 0)] = np.nan
        intrinsics = np.array([camera.intrinsics for camera in self.cameras])[camera_ids]
        is_fisheye = np.array([camera.distortion_model == KANNALA for camera in self.cameras])[camera_ids]
        pixels, by_point, _ = project_points(in_camera, intrinsics, is_fisheye)
        return pixels, by_point @ rotations


@dataclass
class Corners:
    """Detected corners of all cameras, one row per corner."""

    camera_ids: np.ndarray  # (N,) which camera
    point_ids: np.ndarray   # (N,) which 3D point: index in `points`
    pixels: np.ndarray      # (N, 2) where it was detected
    points: np.ndarray      # (P, 3) frame, board and corner id of each 3D point

    def select(self, mask: np.ndarray) -> Corners:
        """Keep only some rows, the numbers of the 3D points don't change."""
        return Corners(self.camera_ids[mask], self.point_ids[mask], self.pixels[mask], self.points)

    def nb_cameras(self) -> np.ndarray:
        """Number of cameras that see each 3D point."""
        return np.bincount(self.point_ids, minlength=len(self.points))


@dataclass
class Measurements:
    """Everything that was measured, one value per corner, square side or board. The tables and charts use it."""

    rig: Rig
    corners: Corners
    points: np.ndarray                                      # (P, 3) triangulated corners, NaN if it is not possible
    reprojection: dict[tuple[int, str], np.ndarray]         # (frame, camera name) -> errors of the calibration, pixels
    single_camera_errors: np.ndarray                        # (N,) see `fit_boards_to_images`
    side_errors: np.ndarray                                 # these 4 are described in `compare_with_boards`
    side_distances: np.ndarray
    corner_errors: np.ndarray
    scales: np.ndarray
    other_cameras: dict[str, tuple[np.ndarray, np.ndarray]]  # camera name -> see `check_with_other_cameras`
    boards: dict[str, list[dict]]                           # see `check_boards`


# --- Metrics ---

def evaluate(folder: Path, keypoints_path: Path | None = None) -> dict:
    """
    Compute all metrics of one calibration.

    Args:
        folder: `save_path` of the calibration
        keypoints_path: Corners to measure with, by default the corners of this calibration

    Returns:
        "summary": the main numbers, "cameras": the numbers of each camera, "boards": see `check_boards`.
        A number is NaN if it can't be measured, for example when no corner is seen by two cameras
    """
    return summarize(measure(folder, keypoints_path))


def measure(folder: Path, keypoints_path: Path | None = None) -> Measurements:
    """Load the results of one calibration and measure all errors. The arguments are the same as in `evaluate`."""
    rig = load_rig(folder / "calibrated_cameras_data.yml")
    objects_path = find_file(folder, "calibrated_objects_data.yml")
    boards = load_boards(objects_path)
    corners = load_corners(keypoints_path or find_file(folder, "detected_keypoints_data.yml"), rig)
    points = triangulate(rig, corners)
    side_errors, side_distances, corner_errors, scales = compare_with_boards(rig, points, corners, boards)
    return Measurements(
        rig=rig,
        corners=corners,
        points=points,
        reprojection=load_reprojection_errors(find_file(folder, "reprojection_error_data.yml")),
        single_camera_errors=fit_boards_to_images(rig, corners, boards),
        side_errors=side_errors,
        side_distances=side_distances,
        corner_errors=corner_errors,
        scales=scales,
        other_cameras={
            camera.name: check_with_other_cameras(rig, corners, camera_id)
            for camera_id, camera in enumerate(rig.cameras)
        },
        boards=check_boards(points, corners, boards, load_board_groups(objects_path)),
    )


def summarize(measured: Measurements) -> dict:
    """Compute the numbers for the tables, see `evaluate`."""
    corners, points = measured.corners, measured.points
    image_errors = {image: float(np.mean(errors)) for image, errors in measured.reprojection.items()}

    cameras = {}
    for camera_id, camera in enumerate(measured.rig.cameras):
        pixel_errors, distances = measured.other_cameras[camera.name]
        is_mine = corners.camera_ids == camera_id
        cameras[camera.name] = {
            "images": len(np.unique(corners.points[corners.point_ids[is_mine], 0])),
            "coverage_percent": coverage_percent(corners.pixels[is_mine], camera.image_size),
            "reprojection_px": mean([error for (_, name), error in image_errors.items() if name == camera.name]),
            "other_cameras_px": mean(pixel_errors),
            "other_cameras_distance": mean(distances),
            "other_cameras_corners": len(pixel_errors),
            "is_checked": bool(np.isfinite(points[corners.point_ids[is_mine], 0]).any()),
        }

    nb_points = int(np.isfinite(points[:, 0]).sum())
    summary = {
        "reprojection_px": mean(list(image_errors.values())),
        "square_side_error": mean(np.abs(measured.side_errors)),
        "square_side_error_p95": percentile_95(np.abs(measured.side_errors)),
        "board_corner_error": mean(measured.corner_errors),
        "board_corner_error_p95": percentile_95(measured.corner_errors),
        "scale_error_percent": 100 * (float(np.median(measured.scales)) - 1) if len(measured.scales) else float("nan"),
        # Each camera has the same weight, otherwise a bad camera with few corners is not visible here
        "other_cameras_px": mean_of_cameras(cameras, "other_cameras_px"),
        "other_cameras_distance": mean_of_cameras(cameras, "other_cameras_distance"),
        "points_3d": nb_points,
        "points_3d_percent": 100 * nb_points / max(1, int((corners.nb_cameras() >= 2).sum())),
    }
    return {"summary": summary, "cameras": cameras, "boards": measured.boards}


def triangulate(rig: Rig, corners: Corners) -> np.ndarray:
    """
    Find the 3D points with the smallest reprojection error.

    Args:
        rig: Calibrated cameras
        corners: Detected corners

    Returns:
        (P, 3) points in the rig coordinates. NaN if a point is seen by one camera or its rays are almost parallel
    """
    result = np.full((len(corners.points), 3), np.nan)
    corners = corners.select(corners.nb_cameras()[corners.point_ids] >= 2)
    used, index = np.unique(corners.point_ids, return_inverse=True)
    if len(used) == 0:
        return result

    # --- First guess: the point closest to all rays ---
    centers, directions = camera_rays(rig, corners)
    to_plane = np.eye(3) - directions[:, :, None] * directions[:, None, :]  # removes the part along the ray
    matrix = sum_by_index(to_plane, index)
    vector = sum_by_index((to_plane @ centers[:, :, None])[:, :, 0], index)
    points = solve(matrix, vector)

    # --- Gauss-Newton: minimize the distance in pixels ---
    for _ in range(10):
        pixels, jacobian = rig.project(corners.camera_ids, points[index])
        transposed = jacobian.transpose(0, 2, 1)
        gradient = (transposed @ (pixels - corners.pixels)[:, :, None])[:, :, 0]
        points = points - solve(sum_by_index(transposed @ jacobian, index), sum_by_index(gradient, index))

    points[~(max_ray_angle_deg(points, index, corners.camera_ids, centers) >= MIN_RAY_ANGLE_DEG)] = np.nan
    result[used] = points
    return result


def compare_with_boards(
    rig: Rig,
    points: np.ndarray,
    corners: Corners,
    boards: dict[int, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compare the triangulated boards with the real ones.

    Args:
        rig: Calibrated cameras
        points: (P, 3) triangulated points
        corners: Detected corners, to know the frame, board and corner of each point
        boards: Board id -> (K, 3) real corners of the board

    Returns:
        side_errors: Measured minus real length of each side of the squares
        side_distances: Distance from each of these sides to the closest camera that sees the board
        corner_errors: Distance between each point and its corner, after the board is moved to its best place
        scales: Size of each measured board divided by its real size
    """
    side_errors, side_distances, corner_errors, scales = [np.empty(0)], [np.empty(0)], [np.empty(0)], []
    camera_centers = np.array([invert_pose(pose)[:3, 3] for pose in rig.poses])
    is_found = np.isfinite(points[:, 0])
    for frame_id, board_id in np.unique(corners.points[is_found, :2], axis=0):
        mask = is_found & (corners.points[:, 0] == frame_id) & (corners.points[:, 1] == board_id)
        board = boards[board_id]
        measured, real = points[mask], board[corners.points[mask, 2]]

        # --- Sides of the squares: pairs of corners with the smallest distance on the board ---
        square_size = square_size_of(board)
        first, second = np.triu_indices(len(real), k=1)
        real_length = np.linalg.norm(real[first] - real[second], axis=1)
        measured_length = np.linalg.norm(measured[first] - measured[second], axis=1)
        is_side = real_length < 1.01 * square_size
        side_errors.append((measured_length - real_length)[is_side])

        # --- Distance to the closest camera ---
        sides = (measured[first] + measured[second])[is_side] / 2
        centers = camera_centers[np.unique(corners.camera_ids[mask[corners.point_ids]])]
        side_distances.append(np.linalg.norm(sides[:, None] - centers, axis=2).min(axis=1))

        # --- Shape and size of the whole board ---
        if len(real) >= MIN_CORNERS_PER_BOARD:
            pose, scale = fit_board(real, measured)
            corner_errors.append(np.linalg.norm(transform_points(pose, real) - measured, axis=1))
            scales.append(scale)
    return (
        np.concatenate(side_errors), np.concatenate(side_distances), np.concatenate(corner_errors), np.array(scales)
    )


def check_boards(
    points: np.ndarray,
    corners: Corners,
    boards: dict[int, np.ndarray],
    groups: list[list[int]],
) -> dict[str, list[dict]]:
    """
    Check what the calibration assumes: the boards are flat, and boards seen together never move relative to each other.

    Only whole boards are used. A bent board then has the same small error of the pose in each frame, not a shift.

    Args:
        points: (P, 3) triangulated points
        corners: Detected corners, to know the frame, board and corner of each point
        boards: Board id -> (K, 3) real corners of the board
        groups: Ids of the boards that are fixed together

    Returns:
        "flatness": for each board how far it is from a plane, from its lowest to its highest corner.
        "shifts": for each pair of fixed boards how far the second one is from its usual place next to the first one
        (mean of its corners), and the frames where it is too far.
        Boards with less than `MIN_FRAMES` frames have NaN, such pairs are skipped
    """
    # --- Pose of each whole board in each frame ---
    poses = {board_id: {} for board_id in boards}           # board id -> frame -> measured_from_real
    heights = {board_id: [] for board_id in boards}         # board id -> distance of each corner from the plane
    is_found = np.isfinite(points[:, 0])
    for frame_id, board_id in np.unique(corners.points[is_found, :2], axis=0).tolist():
        mask = is_found & (corners.points[:, 0] == frame_id) & (corners.points[:, 1] == board_id)
        board = boards[board_id]
        if mask.sum() < len(board):
            continue
        pose, _ = fit_board(board, points[mask])
        poses[board_id][frame_id] = pose
        normal = np.linalg.svd(board - board.mean(axis=0))[2][2]
        heights[board_id].append((transform_points(invert_pose(pose), points[mask]) - board) @ normal)

    # --- Bend: the noise disappears in the median of the frames, the shape of the board stays ---
    flatness = []
    for board_id, board in boards.items():
        is_enough = len(heights[board_id]) >= MIN_FRAMES
        bend = float(np.ptp(np.median(heights[board_id], axis=0))) if is_enough else float("nan")
        flatness.append({
            "board": board_id, "square_size": square_size_of(board), "frames": len(heights[board_id]), "bend": bend,
            "is_bent": bend > MAX_BEND * square_size_of(board),
        })

    # --- Shift: place the second board next to the first one, it must be the same place in all frames ---
    shifts = []
    for first, second in (pair for group in groups for pair in combinations(group, 2)):
        frames = sorted(poses[first].keys() & poses[second].keys())
        if len(frames) < MIN_FRAMES:
            continue
        places = np.array([
            transform_points(invert_pose(poses[first][frame_id]) @ poses[second][frame_id], boards[second])
            for frame_id in frames
        ])
        distances = np.linalg.norm(places - np.median(places, axis=0), axis=2).mean(axis=1)
        is_moved = distances > MAX_SHIFT * square_size_of(boards[second])
        shifts.append({
            "boards": [first, second], "frames": len(frames),
            "shift_median": float(np.median(distances)), "shift_max": float(distances.max()),
            "moved_frames": [frame_id for frame_id, moved in zip(frames, is_moved) if moved],
        })
    return {"flatness": flatness, "shifts": shifts}


def check_with_other_cameras(rig: Rig, corners: Corners, camera_id: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Find the 3D points without this camera, then check where the camera sees them.

    Args:
        rig: Calibrated cameras
        corners: Detected corners
        camera_id: Camera to check

    Returns:
        errors in the image in pixels, and distances between the 3D points and the rays of the camera
    """
    is_mine = corners.camera_ids == camera_id
    points = triangulate(rig, corners.select(~is_mine))
    mine = corners.select(is_mine)
    mine = mine.select(np.isfinite(points[mine.point_ids, 0]))
    pixels, jacobian = rig.project(mine.camera_ids, points[mine.point_ids])
    difference = pixels - mine.pixels

    # A NaN is a point behind the camera: the calibration is completely wrong there, but there is no number for it
    is_visible = np.isfinite(difference[:, 0])
    difference, jacobian = difference[is_visible], jacobian[is_visible]
    # The shortest move of the 3D point that puts it to the right pixel
    moves = (np.linalg.pinv(jacobian) @ difference[:, :, None])[:, :, 0]
    return np.linalg.norm(difference, axis=1), np.linalg.norm(moves, axis=1)


def fit_boards_to_images(rig: Rig, corners: Corners, boards: dict[int, np.ndarray]) -> np.ndarray:
    """
    Fit each board to each image alone, without other cameras: the error shows only the intrinsics and distortion.

    Args:
        rig: Calibrated cameras
        corners: Detected corners
        boards: Board id -> (K, 3) real corners of the board

    Returns:
        (N,) error of each corner in pixels, NaN if its image has only a small piece of the board
    """
    errors = np.full(len(corners.pixels), np.nan)
    alone = Rig(rig.cameras, np.tile(np.eye(4), (len(rig.cameras), 1, 1)))  # points are in the camera coordinates
    _, rays = camera_rays(alone, corners)
    keys = np.column_stack([corners.camera_ids, corners.points[corners.point_ids, :2]])  # camera, frame, board
    views, view_of_corner = np.unique(keys, axis=0, return_inverse=True)
    for view_id, (camera_id, _, board_id) in enumerate(views):
        mask = view_of_corner.ravel() == view_id
        if mask.sum() < MIN_CORNERS_PER_BOARD:
            continue
        board = boards[board_id][corners.points[corners.point_ids[mask], 2]]

        # --- First guess: PnP without distortion ---
        flat_pixels = rays[mask, :2] / rays[mask, 2:]
        _, rvec, tvec = cv2.solvePnP(board, flat_pixels, np.eye(3), None, flags=cv2.SOLVEPNP_SQPNP)

        # --- Gauss-Newton: minimize the distance in pixels ---
        points = transform_points(make_pose(rvec, tvec), board)
        for _ in range(10):
            pixels, by_point = alone.project(corners.camera_ids[mask], points)
            x, y, z, zero = *points.T, np.zeros(len(points))
            by_rotation = np.array([[zero, z, -y], [-z, zero, x], [y, -x, zero]]).transpose(2, 0, 1)
            jacobian = np.concatenate([by_point @ by_rotation, by_point], axis=2).reshape(-1, 6)
            step = np.linalg.lstsq(jacobian, (corners.pixels[mask] - pixels).ravel(), rcond=None)[0]
            points = transform_points(make_pose(step[:3], step[3:]), points)
        errors[mask] = np.linalg.norm(alone.project(corners.camera_ids[mask], points)[0] - corners.pixels[mask], axis=1)
    return errors


def coverage_percent(pixels: np.ndarray, image_size: tuple[int, int]) -> float:
    """Return the part of the image that has detected corners."""
    cells = np.floor(pixels / image_size * COVERAGE_GRID).clip(0, COVERAGE_GRID - 1)
    return 100 * len(np.unique(cells, axis=0)) / COVERAGE_GRID**2


# --- Small helpers ---

def fit_board(real: np.ndarray, measured: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the 4x4 pose that moves the real corners (N, 3) closest to the measured ones, and the measured scale."""
    real_center, measured_center = real.mean(axis=0), measured.mean(axis=0)
    real = real - real_center
    u, singular_values, vt = np.linalg.svd((measured - measured_center).T @ real)
    signs = np.array([1, 1, np.linalg.det(u @ vt)])
    rotation = u @ np.diag(signs) @ vt
    pose = make_pose(rotation, measured_center - rotation @ real_center)
    return pose, (singular_values * signs).sum() / (real**2).sum()


def square_size_of(board: np.ndarray) -> float:
    """Return the size of one square: the smallest distance between two corners."""
    return float(np.linalg.norm(board[1:] - board[0], axis=1).min())


def camera_rays(rig: Rig, corners: Corners) -> tuple[np.ndarray, np.ndarray]:
    """Return the start (N, 3) and the direction (N, 3) of the ray of each corner, in the rig coordinates."""
    centers, directions = np.empty((len(corners.pixels), 3)), np.empty((len(corners.pixels), 3))
    for camera_id, camera in enumerate(rig.cameras):
        mask = corners.camera_ids == camera_id
        if not mask.any():
            continue
        undistort = cv2.fisheye.undistortPoints if camera.distortion_model == KANNALA else cv2.undistortPoints
        rays = undistort(corners.pixels[mask][:, None], camera.camera_matrix, camera.distortion)[:, 0]
        rays = np.column_stack([rays, np.ones(len(rays))])
        rig_from_camera = invert_pose(rig.poses[camera_id])
        directions[mask] = rays / np.linalg.norm(rays, axis=1, keepdims=True) @ rig_from_camera[:3, :3].T
        centers[mask] = rig_from_camera[:3, 3]
    return centers, directions


def max_ray_angle_deg(points: np.ndarray, index: np.ndarray, camera_ids: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Return the biggest angle between two rays of each point."""
    rays = points[index] - centers
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    table = np.full((len(points), camera_ids.max() + 1, 3), np.nan)  # point, camera -> ray
    table[index, camera_ids] = rays
    cosines = table @ table.transpose(0, 2, 1)
    return np.degrees(np.arccos(np.clip(np.nanmin(np.where(np.isnan(cosines), 1, cosines), axis=(1, 2)), -1, 1)))


def sum_by_index(values: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Sum the rows that belong to the same point."""
    result = np.zeros((index.max() + 1, *values.shape[1:]))
    np.add.at(result, index, values)
    return result


def solve(matrices: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Solve many 3x3 systems. The tiny value on the diagonal is for parallel rays, they have no solution."""
    diagonal = 1e-12 * np.trace(matrices, axis1=1, axis2=2)[:, None, None] * np.eye(3)
    return np.linalg.solve(matrices + diagonal, vectors[:, :, None])[:, :, 0]


def mean(values: list[float] | np.ndarray) -> float:
    """Return the mean, NaN if there are no values."""
    return float(np.mean(values)) if len(values) else float("nan")


def mean_of_cameras(cameras: dict[str, dict], key: str) -> float:
    """Return the mean value of the cameras that could be measured."""
    return mean([camera[key] for camera in cameras.values() if not np.isnan(camera[key])])


def percentile_95(values: np.ndarray) -> float:
    """Return the value that is bigger than 95 % of all values, NaN if there are no values."""
    return float(np.percentile(values, 95)) if len(values) else float("nan")


# --- Input files ---

def find_file(folder: Path, name: str) -> Path:
    """Find a supporting file: in `Details`, or next to the main file in old results."""
    path = folder / "Details" / name
    return path if path.is_file() else folder / name


def load_rig(path: Path) -> Rig:
    """Load the cameras from `calibrated_cameras_data.yml`."""
    cameras, poses = [], []
    for name, values in read_yaml(path).items():
        if name == "nb_camera":
            continue
        camera = Camera(len(cameras), name, values["distortion_type"])
        camera.image_size = values["img_width"], values["img_height"]
        camera.set_intrinsics(values["camera_matrix"], values["distortion_vector"])
        cameras.append(camera)
        poses.append(invert_pose(values["camera_pose_matrix"]))
    return Rig(cameras, np.array(poses))


def load_boards(path: Path) -> dict[int, np.ndarray]:
    """Load the corners of each board from `calibrated_objects_data.yml`: board id -> (K, 3)."""
    boards = {}
    for values in read_yaml(path).values():
        x, y, z, board_ids, corner_ids = values["points"].astype(float)
        for board_id in np.unique(board_ids):
            mask = board_ids == board_id
            order = np.argsort(corner_ids[mask])
            boards[int(board_id)] = np.stack([x, y, z], axis=1)[mask][order]
    return boards


def load_board_groups(path: Path) -> list[list[int]]:
    """Load which boards are fixed together from `calibrated_objects_data.yml`: the board ids of each object."""
    return [np.unique(values["points"][3]).astype(int).tolist() for values in read_yaml(path).values()]


def load_corners(path: Path, rig: Rig) -> Corners:
    """Load the corners that the cameras of the rig detected from `detected_keypoints_data.yml`."""
    content = read_yaml(path)
    camera_ids, pixels, keys = [], [], []
    for camera_id, camera in enumerate(rig.cameras):
        if camera.name not in content:
            raise CalibrationError(f"Camera \"{camera.name}\" not found in {path}")
        detections = content[camera.name]
        for frame_id, board_id, points, corner_ids in zip(
            detections["frame_idxs"], detections["board_idxs"], detections["pts_2d"], detections["charuco_idxs"],
        ):
            camera_ids += [camera_id] * len(corner_ids)
            pixels.append(np.reshape(points, (-1, 2)))
            keys += [(frame_id, board_id, corner_id) for corner_id in corner_ids]
    points, point_ids = np.unique(np.array(keys), axis=0, return_inverse=True)
    return Corners(np.array(camera_ids), point_ids.ravel(), np.concatenate(pixels), points)


def load_reprojection_errors(path: Path) -> dict[tuple[int, str], np.ndarray]:
    """Load the errors of all corners from `reprojection_error_data.yml`: (frame, camera name) -> pixels."""
    errors = {}
    for group_name, group in read_yaml(path).items():
        if group_name == "nb_camera_group":
            continue
        for frame_name, frame in group.items():
            if frame_name == "frame_list":
                continue
            for camera_name, values in frame.items():
                if camera_name != "camera_list":
                    errors[int(frame_name.split("_")[-1]), camera_name] = np.ravel(values["error_list"])
    return errors


# --- Output ---

DISTANCE = "distance"   # a unit: replaced by the unit of the calibration, for example mm

SUMMARY_ROWS = [
    # Name, unit, key in the summary, format (not used for distances), what it means
    ("Reprojection error", "px", "reprojection_px", ".3f", "detected corner to the projected one, own images"),
    ("Other cameras check", "px", "other_cameras_px", ".3f", "what a camera sees to what the other cameras say"),
    ("", DISTANCE, "other_cameras_distance", "", "the same as a distance at the board"),
    ("Square side error", DISTANCE, "square_side_error", "", "length of a square side, measured in 3D"),
    ("  95 % are below", DISTANCE, "square_side_error_p95", "", ""),
    ("Board corner error", DISTANCE, "board_corner_error", "", "corner measured in 3D to the ideal flat board"),
    ("  95 % are below", DISTANCE, "board_corner_error_p95", "", ""),
    ("Scale error", "%", "scale_error_percent", "+.3f", "all distances are too long (+) or too short (-)"),
    ("3D points used", "", "points_3d", "d", "corners measured in 3D"),
    ("  of seen by 2+ cameras", "%", "points_3d_percent", ".0f", ""),
]
CAMERA_COLUMNS = [
    # Name, unit, key, format (not used for distances)
    ("images", "", "images", "d"),
    ("coverage", "%", "coverage_percent", ".0f"),
    ("reprojection", "px", "reprojection_px", ".3f"),
    ("others check", "px", "other_cameras_px", ".3f"),
    ("others check", DISTANCE, "other_cameras_distance", ""),
    ("corners checked", "", "other_cameras_corners", "d"),
]
COLUMN_WIDTH = 17


def print_metrics(folders: list[Path], results: list[dict], unit: str) -> None:
    """
    Print the cameras and boards of each calibration, one table that compares the calibrations, and the warnings.

    Args:
        folders: Folders of the calibrations
        results: Their numbers from `summarize`
        unit: Name of the unit of `square_size`, only for the titles
    """
    # 2 decimals for a square of 100 mm, 5 for the same square in meters
    # The sizes come from the corners, so they are rounded: 99.9999 is 100
    squares = sorted({float(f"{b['square_size']:.4g}") for result in results for b in result["boards"]["flatness"]})
    distance_format = f".{max(0, 4 - int(np.floor(np.log10(squares[0]))))}f"
    print(f"\nDistances are in {unit}: a square of the boards is {', '.join(f'{size:g}' for size in squares)} {unit}")

    for number, (folder, result) in enumerate(zip(folders, results), start=1):
        print(f"\n\n[{number}] {folder}")
        print_table(
            "CAMERAS   coverage: part of the image that has corners",
            [(title, unit if of == DISTANCE else of) for title, of, _, _ in CAMERA_COLUMNS],
            {
                name: [to_text(camera[key], form or distance_format) for _, _, key, form in CAMERA_COLUMNS]
                for name, camera in result["cameras"].items()
            },
        )
        print_table(
            "BOARDS   bend: lowest to highest corner, 0 is flat",
            [("whole in frames", ""), ("bend", unit)],
            {
                f"board {board['board']}": [str(board["frames"]), to_text(board["bend"], distance_format)]
                for board in result["boards"]["flatness"]
            },
        )
        if result["boards"]["shifts"]:
            print_table(
                "BOARD PAIRS   shift: from the usual place next to the other board, 0 is fixed together",
                [("both in frames", ""), ("median shift", unit), ("biggest shift", unit), ("moved in frames", "")],
                {
                    "boards {} and {}".format(*pair["boards"]): [
                        str(pair["frames"]), format(pair["shift_median"], distance_format),
                        format(pair["shift_max"], distance_format), str(len(pair["moved_frames"])),
                    ]
                    for pair in result["boards"]["shifts"]
                },
            )

    # --- One column per calibration ---
    print("\n\nSUMMARY   closer to 0 is better")
    print(" " * 34 + "".join(f"{f'[{number}]':>10}" for number in range(1, len(results) + 1)))
    for title, row_unit, key, form, meaning in SUMMARY_ROWS:
        cells = "".join(f"{to_text(result['summary'][key], form or distance_format):>10}" for result in results)
        print(f"  {title:<26}{unit if row_unit == DISTANCE else row_unit:<6}{cells}   {meaning}".rstrip())

    warnings = [
        f"[{number}] {text}"
        for number, result in enumerate(results, start=1) for text in warnings_of(result, unit, distance_format)
    ]
    if warnings:
        print("\n\nWARNINGS")
        for text in warnings:
            print(f"  ⚠️  {text}")


def print_table(title: str, columns: list[tuple[str, str]], rows: dict[str, list[str]]) -> None:
    """Print a table. The columns are (name, unit), the rows are name -> cells."""
    width = max(len(name) for name in rows)
    names, units = ["".join(f"{text:>{COLUMN_WIDTH}}" for text in texts) for texts in zip(*columns)]
    print(f"\n  {title}\n")
    print(f"  {'':<{width}}{names}")
    print(f"  {'':<{width}}{units}".rstrip())
    print("  " + "─" * (width + len(names)))
    for name, cells in rows.items():
        print(f"  {name:<{width}}" + "".join(f"{cell:>{COLUMN_WIDTH}}" for cell in cells))


def warnings_of(result: dict, unit: str, distance_format: str) -> list[str]:
    """Return what makes the calibration less reliable."""
    texts = []
    not_checked = [name for name, camera in result["cameras"].items() if not camera["is_checked"]]
    if not_checked:
        texts.append(f"No common corners with other cameras, the position is NOT checked: {', '.join(not_checked)}")
    squares = {board["board"]: board["square_size"] for board in result["boards"]["flatness"]}
    for board in result["boards"]["flatness"]:
        if board["is_bent"]:
            texts.append(
                f"Board {board['board']} is bent by {board['bend']:{distance_format}} {unit} "
                f"(limit {MAX_BEND * board['square_size']:g} {unit}). The calibration assumes a flat board"
            )
    for pair in result["boards"]["shifts"]:
        if pair["moved_frames"]:
            first, second = pair["boards"]
            texts.append(
                f"Boards {first} and {second} moved relative to each other by up to "
                f"{pair['shift_max']:{distance_format}} {unit} (limit {MAX_SHIFT * squares[second]:g} {unit}). "
                f"The calibration assumes that they are fixed\n"
                f"          Moved in {len(pair['moved_frames'])} of {pair['frames']} frames: "
                f"{frames_to_text(pair['moved_frames'])}"
            )
    return texts


def frames_to_text(frames: list[int]) -> str:
    """Write sorted frame numbers in a short way: "0-5, 7, 9-10"."""
    parts = np.split(frames, np.flatnonzero(np.diff(frames) > 1) + 1)
    return ", ".join(str(part[0]) if len(part) == 1 else f"{part[0]}-{part[-1]}" for part in parts)


def to_text(value: float, form: str) -> str:
    """Format a number, "-" if it could not be measured."""
    return "-" if np.isnan(value) else format(value, form)


def main() -> None:
    """Run the script."""
    parser = argparse.ArgumentParser(description="Measure how good a calibration is, or compare several ones")
    parser.add_argument(
        "-d",
        "--calib_data",
        nargs="+",
        type=Path,
        required=True,
        help="One or more folders with results (save_path of the config)",
    )
    parser.add_argument(
        "--keypoints",
        type=Path,
        help="detected_keypoints_data.yml to measure all calibrations with the same corners. "
        "The best is a recording that was not used for the calibration",
    )
    parser.add_argument(
        "--unit",
        default="mm",
        help="Name of the unit of square_size in the config of the calibration, only for the tables. Default: mm",
    )
    args = parser.parse_args()

    try:
        measurements = [measure(folder, args.keypoints) for folder in args.calib_data]
    except CalibrationError as error:
        raise SystemExit(f"ERROR: {error}") from error
    results = [summarize(measured) for measured in measurements]
    print_metrics(args.calib_data, results, args.unit)

    print()
    for folder, result in zip(args.calib_data, results):
        path = folder / "Details" / "metrics.json"
        path.parent.mkdir(exist_ok=True)  # old results don't have this folder
        content = {"keypoints": str(args.keypoints) if args.keypoints else None, **result}
        content = json.loads(json.dumps(content), parse_constant=lambda _: None)  # NaN is not allowed in JSON
        path.write_text(json.dumps(content, indent=2), encoding="utf-8")
        print(f"✅ Saved to {path}")

    try:
        from calibration_charts import save_charts
    except ImportError:
        print("ℹ️  No charts, they need matplotlib: pip install matplotlib")
        return
    for folder, measured in zip(args.calib_data, measurements):
        save_charts(measured, folder / "Charts")
        print(f"✅ Charts are in {folder / 'Charts'}")


if __name__ == "__main__":
    main()
