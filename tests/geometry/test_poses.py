"""Tests of the pose functions."""
from __future__ import annotations

# === Third-Party Libraries ===
import numpy as np
import pytest

# === Local ===
from mc_calib.geometry.poses import (
    average_poses,
    invert_pose,
    make_pose,
    pose_to_vector,
    rotation_angle_deg,
    transform_points,
)


def test_invert_pose() -> None:
    """A point goes to another frame and back."""
    pose = make_pose(np.array([0.1, -0.7, 2.0]), [1, 2, 3])
    points = np.array([[1.0, 2.0, 3.0], [-4.0, 0.0, 1.0]])
    np.testing.assert_allclose(transform_points(invert_pose(pose), transform_points(pose, points)), points)


def test_pose_to_vector() -> None:
    """6 numbers describe the same pose."""
    vector = np.array([0.1, -0.7, 2.0, 1, 2, 3])
    np.testing.assert_allclose(pose_to_vector(make_pose(vector[:3], vector[3:])), vector)


@pytest.mark.parametrize("quaternion_averaging", [False, True])
@pytest.mark.parametrize("angle", [0.0, np.pi / 2, np.pi])
def test_average_poses(angle: float, quaternion_averaging: bool) -> None:
    """The noise is averaged. Near 180 degrees the rotation vector jumps from +180 to -180, it must not matter."""
    rng = np.random.default_rng(0)
    poses = [make_pose(np.array([0, angle, 0]) + rng.normal(0, 0.01, 3), rng.normal(5, 0.01, 3)) for _ in range(101)]

    average = average_poses(poses, quaternion_averaging)

    assert rotation_angle_deg(average[:3, :3].T @ make_pose(np.array([0, angle, 0]), np.zeros(3))[:3, :3]) < 0.5
    np.testing.assert_allclose(average[:3, 3], 5, atol=0.01)
