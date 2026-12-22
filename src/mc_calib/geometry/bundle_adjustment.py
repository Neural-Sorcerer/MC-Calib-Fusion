"""
Bundle Adjustment
=================

Moves all unknowns together until the projected corners are as close as possible to the detected ones.

One corner goes from its board to the image through a chain of poses:

    corner on the board
        --board pose-->             corner on the object
        --object pose-->            corner in the camera group
        --camera pose-->            corner in the camera
        --intrinsics-->             pixel

Every step of the pipeline uses this same chain. The steps differ only in what is already known (fixed):

    step                      camera poses    board poses    intrinsics
    intrinsics of a camera    fixed           fixed          refined
    3D object                 fixed           refined        fixed
    camera group              refined         refined        fixed / refined

The object poses are always refined.
Refined intrinsics can be held near their initial values: the "prior" adds errors that grow when the intrinsics
move a grid of pixels away from where the initial intrinsics put them (sigma in pixels per camera).
The solver is Levenberg-Marquardt with the Huber loss, the same method and settings as Ceres in the C++ version.
"""
from __future__ import annotations

# === Standard Libraries ===
import logging
from collections.abc import Hashable
from dataclasses import dataclass

# === Third-Party Libraries ===
import cv2
import numpy as np

# === Local ===
from mc_calib.geometry.poses import make_pose, pose_to_vector
from mc_calib.geometry.projection import project_points
from mc_calib.models.camera import FIXED, KANNALA, Camera


__all__ = ["BundleAdjustment"]

log = logging.getLogger(__name__)

HUBER_THRESHOLD = 1.0       # pixels, corners with a larger error have less influence
COST_TOLERANCE = 1e-8       # stop when the relative change of the cost is smaller
STEP_TOLERANCE = 1e-8       # stop when the relative change of the unknowns is smaller
PRIOR_GRID = 9, 7           # pixels of the prior: columns, rows over the image
PRIOR_MARGIN = 0.05         # share of the image size without prior pixels at each border

# Derivatives of one corner are stored in 27 columns: "shared" unknowns first, then the pose of the object
CAMERA_COLS = slice(0, 6)
BOARD_COLS = slice(6, 12)
INTRINSICS_COLS = slice(12, 21)
NB_SHARED_COLS = 21
OBJECT_COLS = slice(21, 27)


@dataclass
class _BoardView:
    """Corners of one board in one image. Camera, object and board are row numbers in the arrays of unknowns."""

    camera: int
    object: int
    board: int
    points_3d: np.ndarray
    points_2d: np.ndarray


@dataclass
class _Unknowns:
    """Everything that can be refined. Poses are 6 numbers: Rodrigues rotation vector and translation."""

    cameras: np.ndarray     # (nb cameras, 6)
    boards: np.ndarray      # (nb boards, 6)
    intrinsics: np.ndarray  # (nb cameras, 9)
    objects: np.ndarray     # (nb object poses, 6)

    def shared(self) -> np.ndarray:
        """Return the unknowns that are used in many frames as one vector."""
        return np.concatenate([self.cameras.ravel(), self.boards.ravel(), self.intrinsics.ravel()])

    def moved(self, shared_step: np.ndarray, object_step: np.ndarray) -> _Unknowns:
        """Return new unknowns after a step."""
        cameras, boards, intrinsics = np.split(
            self.shared() + shared_step, [self.cameras.size, self.cameras.size + self.boards.size]
        )
        return _Unknowns(
            cameras.reshape(-1, 6), boards.reshape(-1, 6), intrinsics.reshape(-1, 9), self.objects + object_step
        )


class BundleAdjustment:
    """
    Joint refinement of camera poses, object poses, board poses and intrinsics.

    Usage: create it with the initial poses, add all visible boards with `add_board_view`, call `solve`.
    The refined values are written back to the given dicts and cameras.
    """

    def __init__(
        self,
        cameras: dict[int, Camera],
        camera_poses: dict[int, np.ndarray],
        object_poses: dict[Hashable, np.ndarray],
        board_poses: dict[int, np.ndarray],
        fixed_cameras: set[int],
        fixed_boards: set[int],
        refine_intrinsics: bool,
    ) -> None:
        """
        Initialize the problem.

        Args:
            cameras: Camera id -> camera
            camera_poses: Camera id -> 4x4 pose camera_from_group
            object_poses: Any key -> 4x4 pose group_from_object, usually one per frame
            board_poses: Board id -> 4x4 pose object_from_board
            fixed_cameras: Cameras whose poses are not refined
            fixed_boards: Boards whose poses are not refined
            refine_intrinsics: True to refine also the focal length, principal point and distortion,
                except for the cameras with fixed intrinsics
        """
        self.cameras = [cameras[camera_id] for camera_id in camera_poses]
        self.camera_poses = camera_poses
        self.object_poses = object_poses
        self.board_poses = board_poses
        self.refine_intrinsics = refine_intrinsics
        self._views: list[_BoardView] = []

        # id -> row number in the arrays of unknowns
        self._camera_rows = {key: row for row, key in enumerate(camera_poses)}
        self._object_rows = {key: row for row, key in enumerate(object_poses)}
        self._board_rows = {key: row for row, key in enumerate(board_poses)}

        # Which shared unknowns can move
        is_free_camera = np.array([key not in fixed_cameras for key in camera_poses])
        is_free_board = np.array([key not in fixed_boards for key in board_poses])
        is_free_intrinsic = np.zeros((len(self.cameras), 9), dtype=bool)
        if refine_intrinsics:
            for row, camera in enumerate(self.cameras):
                is_free_intrinsic[row, :4 + camera.nb_distortion] = camera.intrinsic_sigma != FIXED
        self._is_free = np.concatenate([
            np.repeat(is_free_camera, 6), np.repeat(is_free_board, 6), is_free_intrinsic.ravel(),
        ])

        # Prior of the cameras with a sigma: row, rays from the camera, their pixels with the initial intrinsics
        self._priors = [
            (row, *_prior_pixels(camera)) for row, camera in enumerate(self.cameras)
            if refine_intrinsics and camera.intrinsic_sigma > 0 and camera.initial_intrinsics is not None
        ]

    def add_board_view(
        self,
        camera_id: int,
        object_key: Hashable,
        board_id: int,
        points_3d: np.ndarray,
        points_2d: np.ndarray,
    ) -> None:
        """
        Add the corners of one board detected in one image.

        Args:
            camera_id: Key in `camera_poses`
            object_key: Key in `object_poses`
            board_id: Key in `board_poses`
            points_3d: (N, 3) corners in the coordinates of the board
            points_2d: (N, 2) detected pixels
        """
        self._views.append(_BoardView(
            self._camera_rows[camera_id], self._object_rows[object_key], self._board_rows[board_id],
            points_3d, points_2d,
        ))

    def solve(self, max_iterations: int) -> float:
        """
        Run the optimization and write the result back to the poses and cameras.

        Args:
            max_iterations: Max number of steps, usually 5-30 are enough

        Returns:
            Final cost: half of the sum of the squared errors (with the Huber loss)
        """
        self._prepare_corners()
        unknowns = _Unknowns(
            cameras=np.array([pose_to_vector(pose) for pose in self.camera_poses.values()]),
            boards=np.array([pose_to_vector(pose) for pose in self.board_poses.values()]),
            intrinsics=np.array([camera.intrinsics for camera in self.cameras]),
            objects=np.array([pose_to_vector(pose) for pose in self.object_poses.values()]),
        )
        errors, derivatives = self._compute_errors(unknowns)
        priors = self._compute_priors(unknowns)
        cost = first_cost = _total_cost(errors, priors)

        # --- Levenberg-Marquardt ---
        # Large trust -> big fast steps (Gauss-Newton). Small trust -> small safe steps (gradient descent)
        trust, shrink = 1e4, 2.0
        system = self._build_system(errors, derivatives, priors)
        nb_steps = 0
        for nb_steps in range(1, max_iterations + 1):
            shared_step, object_step, expected_decrease = self._solve_system(system, 1 / trust)
            new_unknowns = unknowns.moved(shared_step, object_step)
            new_errors, new_derivatives = self._compute_errors(new_unknowns)
            new_priors = self._compute_priors(new_unknowns)
            new_cost = _total_cost(new_errors, new_priors)

            quality = (cost - new_cost) / max(expected_decrease, 1e-300)  # 1.0: the step worked as expected
            if np.isfinite(new_cost) and quality > 1e-3:
                # Good step: accept it and trust more
                is_converged = cost - new_cost <= COST_TOLERANCE * cost
                unknowns, errors, derivatives, priors, cost = (
                    new_unknowns, new_errors, new_derivatives, new_priors, new_cost
                )
                trust, shrink = min(trust / max(1 / 3, 1 - (2 * quality - 1) ** 3), 1e16), 2.0
                if is_converged:
                    break
                system = self._build_system(errors, derivatives, priors)
            else:
                # Bad step: forget it and try a smaller one
                trust, shrink = trust / shrink, shrink * 2

            step_size = np.hypot(np.linalg.norm(shared_step), np.linalg.norm(object_step))
            size = np.hypot(np.linalg.norm(unknowns.shared()), np.linalg.norm(unknowns.objects))
            if step_size <= STEP_TOLERANCE * size:
                break

        log.debug(
            "Optimization: %d corners, cost %.2f -> %.2f in %d iterations", len(errors), first_cost, cost, nb_steps,
        )
        self._write_back(unknowns)
        return cost

    def _prepare_corners(self) -> None:
        """Put the corners of all views into common arrays, this way numpy handles them all at once."""
        nb_corners = [len(view.points_3d) for view in self._views]
        self._points_3d = np.concatenate([view.points_3d for view in self._views])
        self._points_2d = np.concatenate([view.points_2d for view in self._views])
        self._camera_of_corner = np.repeat([view.camera for view in self._views], nb_corners)
        self._object_of_corner = np.repeat([view.object for view in self._views], nb_corners)
        self._board_of_corner = np.repeat([view.board for view in self._views], nb_corners)
        self._is_fisheye = np.array([cam.distortion_model == KANNALA for cam in self.cameras])[self._camera_of_corner]

        # Corners of view i are in the rows [ends[i] - nb_corners[i], ends[i])
        ends = np.cumsum(nb_corners)
        self._rows_of_view = [slice(end - nb, end) for end, nb in zip(ends, nb_corners)]

        # Position of the 21 shared unknowns of each view in the vector of all shared unknowns
        first_board = 6 * len(self.camera_poses)
        first_intrinsic = self._first_intrinsic = first_board + 6 * len(self.board_poses)
        self._shared_of_view = [
            np.concatenate([
                np.arange(6) + 6 * view.camera,
                np.arange(6) + 6 * view.board + first_board,
                np.arange(9) + 9 * view.camera + first_intrinsic,
            ])
            for view in self._views
        ]

    def _compute_errors(self, unknowns: _Unknowns) -> tuple[np.ndarray, np.ndarray]:
        """
        Project all corners with the current unknowns.

        Returns:
            projected - detected pixels (N, 2) and their derivatives by the unknowns of each corner (N, 2, 27)
        """
        # --- Move the corners: board -> object -> camera group -> camera ---
        in_object, board_rotation, d_by_board = _rotate_and_shift(
            self._points_3d, unknowns.boards, self._board_of_corner)
        in_group, object_rotation, d_by_object = _rotate_and_shift(
            in_object, unknowns.objects, self._object_of_corner)
        in_camera, camera_rotation, d_by_camera = _rotate_and_shift(
            in_group, unknowns.cameras, self._camera_of_corner)

        with np.errstate(all="ignore"):  # a bad step can give infinite values, `solve` rejects it
            pixels, d_by_point, d_by_intrinsics = project_points(
                in_camera, unknowns.intrinsics[self._camera_of_corner], self._is_fisheye)

            # --- Chain rule: go back from the pixel to each pose ---
            derivatives = np.empty((len(pixels), 2, 27))
            derivatives[:, :, INTRINSICS_COLS] = d_by_intrinsics
            derivatives[:, :, CAMERA_COLS] = d_by_point @ d_by_camera
            d_by_point = d_by_point @ camera_rotation
            derivatives[:, :, OBJECT_COLS] = d_by_point @ d_by_object
            d_by_point = d_by_point @ object_rotation
            derivatives[:, :, BOARD_COLS] = d_by_point @ d_by_board
        return pixels - self._points_2d, derivatives

    def _compute_priors(self, unknowns: _Unknowns) -> list[tuple[int, np.ndarray, np.ndarray]]:
        """
        Project the rays of the prior with the current intrinsics.

        The errors are divided by sigma * sqrt(number of pixels): the whole grid weighs like one corner whose
        error is the RMS shift of the grid in sigmas. So the images decide where they can, the prior only holds
        the intrinsics that the boards don't constrain.

        Returns:
            For each camera with a prior: its row, weighted errors (2M,) and their derivatives by the intrinsics (2M, 9)
        """
        priors = []
        for row, rays, initial_pixels in self._priors:
            camera = self.cameras[row]
            pixels, _, d_by_intrinsics = project_points(
                rays, np.tile(unknowns.intrinsics[row], (len(rays), 1)),
                np.full(len(rays), camera.distortion_model == KANNALA),
            )
            weight = 1 / (camera.intrinsic_sigma * np.sqrt(len(rays)))
            priors.append((row, weight * (pixels - initial_pixels).ravel(), weight * d_by_intrinsics.reshape(-1, 9)))
        return priors

    def _build_system(
        self, errors: np.ndarray, derivatives: np.ndarray, priors: list[tuple[int, np.ndarray, np.ndarray]],
    ) -> tuple[np.ndarray, ...]:
        """
        Build the normal equations H * step = -g.

        H is split in blocks because most of it is zero: two object poses never depend on each other.

        Returns:
            H of the shared unknowns (S, S), H between objects and shared unknowns (V, S, 6),
            H of each object (V, 6, 6), g of the shared unknowns (S,), g of each object (V, 6)
        """
        # Huber loss: corners with large errors get a smaller weight
        error_sizes = np.linalg.norm(errors, axis=1)
        weights = np.sqrt(np.minimum(1, HUBER_THRESHOLD / np.maximum(error_sizes, 1e-12)))
        errors = errors * weights[:, None]
        derivatives = derivatives * weights[:, None, None]

        nb_shared, nb_objects = len(self._is_free), len(self.object_poses)
        h_shared = np.zeros((nb_shared, nb_shared))
        h_mixed = np.zeros((nb_objects, nb_shared, 6))
        h_objects = np.zeros((nb_objects, 6, 6))
        g_shared = np.zeros(nb_shared)
        g_objects = np.zeros((nb_objects, 6))

        # All corners of one view have the same unknowns, so add them at once
        for view, rows, shared in zip(self._views, self._rows_of_view, self._shared_of_view):
            jacobian = derivatives[rows].reshape(-1, 27)
            hessian = jacobian.T @ jacobian
            gradient = jacobian.T @ errors[rows].ravel()
            h_shared[np.ix_(shared, shared)] += hessian[:NB_SHARED_COLS, :NB_SHARED_COLS]
            h_mixed[view.object][shared] += hessian[:NB_SHARED_COLS, OBJECT_COLS]
            h_objects[view.object] += hessian[OBJECT_COLS, OBJECT_COLS]
            g_shared[shared] += gradient[:NB_SHARED_COLS]
            g_objects[view.object] += gradient[OBJECT_COLS]

        # The prior depends only on the intrinsics of its camera
        for row, prior_errors, prior_derivatives in priors:
            columns = self._first_intrinsic + 9 * row + np.arange(9)
            h_shared[np.ix_(columns, columns)] += prior_derivatives.T @ prior_derivatives
            g_shared[columns] += prior_derivatives.T @ prior_errors

        free = self._is_free
        return h_shared[np.ix_(free, free)], h_mixed[:, free], h_objects, g_shared[free], g_objects

    def _solve_system(self, system: tuple[np.ndarray, ...], damping: float) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Find the next step with the Schur complement: first the few shared unknowns, then each object alone.

        Args:
            system: Output of `_build_system`
            damping: Larger value -> smaller step

        Returns:
            step of the shared unknowns, step of the object poses (V, 6), expected decrease of the cost
        """
        h_shared, h_mixed, h_objects, g_shared, g_objects = system
        shared_damping = damping * np.maximum(np.diag(h_shared), 1e-6)
        object_damping = damping * np.maximum(np.einsum("vii->vi", h_objects), 1e-6)

        # --- Remove the objects from the equations ---
        inv_objects = np.linalg.inv(h_objects + object_damping[:, :, None] * np.eye(6))
        mixed_inv = h_mixed @ inv_objects
        reduced_h = h_shared + np.diag(shared_damping) - np.einsum("vsi,vti->st", mixed_inv, h_mixed, optimize=True)
        reduced_g = g_shared - np.einsum("vsi,vi->s", mixed_inv, g_objects)

        # --- Shared unknowns. The scale makes pixels, radians and millimeters comparable ---
        scale = 1 / np.sqrt(np.diag(h_shared) + shared_damping)
        shared_step = -scale * np.linalg.solve(reduced_h * np.outer(scale, scale), scale * reduced_g)

        # --- Objects ---
        object_step = -np.einsum("vij,vj->vi", inv_objects, g_objects + np.einsum("vsi,s->vi", h_mixed, shared_step))

        expected_decrease = 0.5 * (
            np.sum(shared_damping * shared_step**2) + np.sum(object_damping * object_step**2)
            - g_shared @ shared_step - np.sum(g_objects * object_step)
        )
        full_shared_step = np.zeros(len(self._is_free))
        full_shared_step[self._is_free] = shared_step
        return full_shared_step, object_step, expected_decrease

    def _write_back(self, unknowns: _Unknowns) -> None:
        """Save the refined values to the dicts and cameras given in `__init__`."""
        for poses, vectors in (
            (self.camera_poses, unknowns.cameras),
            (self.object_poses, unknowns.objects),
            (self.board_poses, unknowns.boards),
        ):
            for key, vector in zip(poses, vectors):
                poses[key] = make_pose(vector[:3], vector[3:])
        for camera, intrinsics in zip(self.cameras, unknowns.intrinsics):
            camera.intrinsics = intrinsics.copy()


def _total_cost(errors: np.ndarray, priors: list[tuple[int, np.ndarray, np.ndarray]]) -> float:
    """Cost of the corners with the Huber loss plus half of the sum of the squared prior errors."""
    return _huber_cost(errors) + sum(0.5 * float(prior_errors @ prior_errors) for _, prior_errors, _ in priors)


def _prior_pixels(camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    """
    Rays from the camera through a grid of pixels, found with the initial intrinsics.

    Pixels whose ray can't be found exactly are left out, for example outside the image circle of a fisheye.

    Returns:
        rays (M, 3) on the plane z = 1 and their pixels (M, 2) with the initial intrinsics
    """
    initial = camera.initial_intrinsics
    matrix = np.array([[initial[0], 0, initial[2]], [0, initial[1], initial[3]], [0, 0, 1]])
    distortion = initial[4:4 + camera.nb_distortion]
    is_fisheye = camera.distortion_model == KANNALA

    width, height = camera.image_size
    columns, rows = PRIOR_GRID
    u, v = np.meshgrid(
        np.linspace(PRIOR_MARGIN, 1 - PRIOR_MARGIN, columns) * width,
        np.linspace(PRIOR_MARGIN, 1 - PRIOR_MARGIN, rows) * height,
    )
    grid = np.stack([u.ravel(), v.ravel()], axis=1)[:, None]

    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)
    if is_fisheye:
        normalized = cv2.fisheye.undistortPoints(grid, matrix, distortion, criteria=criteria)
    else:
        normalized = cv2.undistortPointsIter(grid, matrix, distortion, None, None, criteria)
    rays = np.column_stack([normalized[:, 0], np.ones(len(normalized))])

    pixels = project_points(rays, np.tile(initial, (len(rays), 1)), np.full(len(rays), is_fisheye))[0]
    is_exact = np.linalg.norm(pixels - grid[:, 0], axis=1) < 0.01
    return rays[is_exact], pixels[is_exact]


def _huber_cost(errors: np.ndarray) -> float:
    """Half of the sum of squared errors. After the threshold the cost grows linearly, not quadratically."""
    with np.errstate(all="ignore"):
        squared = np.sum(errors**2, axis=1)
        linear = 2 * HUBER_THRESHOLD * np.sqrt(squared) - HUBER_THRESHOLD**2
        return float(0.5 * np.sum(np.where(squared <= HUBER_THRESHOLD**2, squared, linear)))


def _rotate_and_shift(
    points: np.ndarray, poses: np.ndarray, pose_of_point: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Move points, each one with its own pose.

    Args:
        points: (N, 3) points
        poses: (P, 6) poses: Rodrigues rotation vector and translation
        pose_of_point: (N,) row of the pose of each point

    Returns:
        moved points (N, 3), rotation matrix of each point (N, 3, 3),
        derivative of the moved points by the 6 numbers of the pose (N, 3, 6)
    """
    rotations, right_jacobians = _rodrigues(poses[:, :3])
    rotation = rotations[pose_of_point]
    moved = np.einsum("nij,nj->ni", rotation, points) + poses[pose_of_point, 3:]

    by_pose = np.empty((len(points), 3, 6))
    by_pose[:, :, :3] = -rotation @ _cross_matrix(points) @ right_jacobians[pose_of_point]
    by_pose[:, :, 3:] = np.eye(3)
    return moved, rotation, by_pose


def _rodrigues(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert (P, 3) rotation vectors to matrices.

    Returns:
        rotation matrices R (P, 3, 3) and right Jacobians J (P, 3, 3): R(v + dv) = R(v) * R(J * dv)
    """
    angle = np.maximum(np.linalg.norm(vectors, axis=1), 1e-8)[:, None, None]
    cross = _cross_matrix(vectors)
    cross_2 = cross @ cross
    sin_term = np.sin(angle) / angle
    cos_term = 2 * np.sin(angle / 2) ** 2 / angle**2  # (1 - cos) / angle^2, exact also for small angles
    rotations = np.eye(3) + sin_term * cross + cos_term * cross_2
    right_jacobians = np.eye(3) - cos_term * cross + (1 - sin_term) / angle**2 * cross_2
    return rotations, right_jacobians


def _cross_matrix(vectors: np.ndarray) -> np.ndarray:
    """Return (N, 3, 3) matrices M with M @ p = cross(vector, p)."""
    x, y, z = vectors.T
    zero = np.zeros_like(x)
    return np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=1).reshape(-1, 3, 3)
