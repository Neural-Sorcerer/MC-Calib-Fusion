"""
Target Poses
============

Finds the pose of a TV or a marker from all cameras that see it. The cameras are fixed: their calibration is trusted.
"""
from __future__ import annotations

# === Standard Libraries ===
from dataclasses import dataclass, field

# === Third-Party Libraries ===
import cv2
import numpy as np

# === Local ===
from mc_calib.geometry.poses import make_pose, transform_points
from mc_calib.geometry.projection import project_points
from mc_calib.models.camera import KANNALA
from mc_calib.scene.detection import Sighting
from mc_calib.scene.rig import MIN_DEPTH, RigCamera, undistort


__all__ = ["TargetFit", "fit_target", "reprojection_errors", "single_camera_poses"]

HUBER_PX = 1.0          # errors above it count less in the optimization
OUTLIER_PX = 5.0        # a camera whose median error is above it disagrees with the others: it is left out
MAX_ITERATIONS = 50
BEHIND_PX = 1e3         # error of a point behind the camera


@dataclass
class TargetFit:
    """Pose of a target and how well each camera agrees with it."""

    pose: np.ndarray                                        # 4x4 ref_from_target
    errors_px: dict[str, float]                             # camera -> median reprojection error
    left_out: list[str] = field(default_factory=list)       # cameras that disagree, not used for the pose

    @property
    def cameras(self) -> list[str]:
        """Cameras used for the pose."""
        return [name for name in self.errors_px if name not in self.left_out]


def fit_target(
    points: np.ndarray,
    sightings: list[Sighting],
    cameras: dict[str, RigCamera],
    min_cameras: int,
) -> TargetFit | None:
    """
    Find the pose of a target seen by one or several cameras.

    Args:
        points: (N, 3) points of the target in its own coordinates
        sightings: The target in the images of the cameras
        cameras: Calibrated cameras by name
        min_cameras: Fewer cameras are not enough, even after leaving out the ones that disagree

    Returns:
        The pose, or None if the target is not seen by enough cameras
    """
    sightings = [s for s in sightings if len(s.point_ids) >= 4]
    if len({s.camera for s in sightings}) < min_cameras:
        return None

    # --- Start from the best pose seen by a single camera ---
    starts = [pose for s in sightings for pose in single_camera_poses(points, s, cameras[s.camera])]
    if not starts:
        return None
    pose = min(starts, key=lambda start: _cost(start, points, sightings, cameras))
    pose = _refine(pose, points, sightings, cameras)

    # --- Leave out the camera that disagrees most, refine again, until all agree ---
    # One at a time: a bad camera pulls the pose, so a good camera can look bad until the bad one is out
    left_out = []
    while True:
        errors = {s.camera: float(np.median(reprojection_errors(pose, points, s, cameras[s.camera])))
                  for s in sightings}
        kept = [s for s in sightings if s.camera not in left_out]
        worst = max((s.camera for s in kept), key=lambda name: errors[name])
        if errors[worst] <= OUTLIER_PX:
            return TargetFit(pose, errors, left_out)
        if len({s.camera for s in kept}) <= min_cameras:
            return None
        left_out.append(worst)
        pose = _refine(pose, points, [s for s in kept if s.camera != worst], cameras)


def reprojection_errors(pose: np.ndarray, points: np.ndarray, sighting: Sighting, rig_camera: RigCamera) -> np.ndarray:
    """Return the distance in pixels between each detected point and its projection (BEHIND_PX behind the camera)."""
    pixels, is_front = rig_camera.project(transform_points(pose, points[sighting.point_ids]))
    return np.where(is_front, np.linalg.norm(pixels - sighting.pixels, axis=1), BEHIND_PX)


def single_camera_poses(points: np.ndarray, sighting: Sighting, rig_camera: RigCamera) -> list[np.ndarray]:
    """Return the poses ref_from_target that one camera alone sees: the target is flat, IPPE gives 2 solutions."""
    normalized = undistort(rig_camera.camera, sighting.pixels)
    try:
        nb_solutions, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            points[sighting.point_ids], normalized, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE,
        )
    except cv2.error:
        return []   # the points are on one line
    return [rig_camera.ref_from_camera @ make_pose(rvecs[i], tvecs[i]) for i in range(nb_solutions)]


def _cost(pose: np.ndarray, points: np.ndarray, sightings: list[Sighting], cameras: dict[str, RigCamera]) -> float:
    """Return the robust cost of a pose: squares of small errors, linear for large ones (Huber)."""
    errors = np.concatenate([reprojection_errors(pose, points, s, cameras[s.camera]) for s in sightings])
    return float(np.where(errors < HUBER_PX, errors**2, 2 * HUBER_PX * errors - HUBER_PX**2).sum())


def _refine(
    pose: np.ndarray,
    points: np.ndarray,
    sightings: list[Sighting],
    cameras: dict[str, RigCamera],
) -> np.ndarray:
    """Minimize the robust reprojection error over the 6 parameters of the pose (Levenberg-Marquardt)."""
    damping, cost = 1e-3, _cost(pose, points, sightings, cameras)
    for _ in range(MAX_ITERATIONS):
        normal_matrix, gradient = np.zeros((6, 6)), np.zeros(6)
        for sighting in sightings:
            jacobian, residuals = _jacobian(pose, points[sighting.point_ids], sighting.pixels, cameras[sighting.camera])
            norms = np.linalg.norm(residuals, axis=1)
            weights = np.repeat(np.where(norms < HUBER_PX, 1.0, HUBER_PX / np.maximum(norms, 1e-12)), 2)
            jacobian, residuals = jacobian.reshape(-1, 6), residuals.ravel()
            normal_matrix += jacobian.T @ (weights[:, None] * jacobian)
            gradient += jacobian.T @ (weights * residuals)

        # Try the step, make it shorter if the cost grows
        while damping < 1e8:
            step = np.linalg.solve(normal_matrix + damping * np.diag(np.diag(normal_matrix) + 1e-9), -gradient)
            candidate = make_pose(cv2.Rodrigues(step[:3])[0] @ pose[:3, :3], pose[:3, 3] + step[3:])
            candidate_cost = _cost(candidate, points, sightings, cameras)
            if candidate_cost <= cost:
                break
            damping *= 10
        else:
            return pose
        is_converged = cost - candidate_cost < 1e-10 * max(cost, 1.0)
        pose, cost, damping = candidate, candidate_cost, max(damping / 10, 1e-7)
        if is_converged:
            break
    return pose


def _jacobian(
    pose: np.ndarray,
    points: np.ndarray,
    pixels: np.ndarray,
    rig_camera: RigCamera,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the derivatives (N, 2, 6) of the projections by a small rotation and shift of the target, and the
    residuals (N, 2). Points behind the camera get zeros.
    """
    points_ref = transform_points(pose, points)
    camera_from_ref = rig_camera.camera_from_ref
    points_camera = transform_points(camera_from_ref, points_ref)
    is_front = points_camera[:, 2] > MIN_DEPTH

    camera = rig_camera.camera
    is_fisheye = np.full(len(points), camera.distortion_model == KANNALA)
    safe = np.where(is_front[:, None], points_camera, [0, 0, 1])
    projected, d_pixel_d_point, _ = project_points(safe, np.tile(camera.intrinsics, (len(points), 1)), is_fisheye)

    # The pose turns around the reference origin: d(R x + t) = -[R x] dw + dt
    rotated = points_ref - pose[:3, 3]
    d_point_d_pose = np.zeros((len(points), 3, 6))
    d_point_d_pose[:, :, :3] = -_cross_matrix(rotated)
    d_point_d_pose[:, :, 3:] = np.eye(3)
    jacobian = d_pixel_d_point @ camera_from_ref[:3, :3] @ d_point_d_pose
    residuals = projected - pixels
    return np.where(is_front[:, None, None], jacobian, 0), np.where(is_front[:, None], residuals, 0)


def _cross_matrix(vectors: np.ndarray) -> np.ndarray:
    """Return the (N, 3, 3) matrices [v]x, so that [v]x @ w = v x w."""
    x, y, z = vectors.T
    zero = np.zeros_like(x)
    return np.stack([
        np.stack([zero, -z, y], axis=1),
        np.stack([z, zero, -x], axis=1),
        np.stack([-y, x, zero], axis=1),
    ], axis=1)
