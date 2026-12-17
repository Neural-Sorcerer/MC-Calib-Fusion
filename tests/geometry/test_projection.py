"""Tests of the camera models: pixels are compared with OpenCV, derivatives with small numeric steps."""
from __future__ import annotations

# === Third-Party Libraries ===
import cv2
import numpy as np
import pytest

# === Local ===
from mc_calib.geometry.projection import project_points
from tests.synthetic import INTRINSICS


POINTS = np.random.default_rng(0).uniform([-1, -1, 1], [1, 1, 3], (50, 3))
# The numeric derivative must also work for points on the optical axis
POINTS[0] = [0, 0, 1]


def project(points: np.ndarray, intrinsics: np.ndarray, model: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project all points with the same camera."""
    return project_points(points, np.tile(intrinsics, (len(points), 1)), np.full(len(points), model == 1))


@pytest.mark.parametrize("model", [0, 1])
def test_same_pixels_as_opencv(model: int) -> None:
    """The models must be the same as in OpenCV, because other programs read our results with it."""
    fx, fy, cx, cy, *distortion = INTRINSICS[model]
    matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    if model == 0:
        expected, _ = cv2.projectPoints(POINTS, np.zeros(3), np.zeros(3), matrix, np.array(distortion))
    else:
        expected, _ = cv2.fisheye.projectPoints(
            POINTS[None], np.zeros(3), np.zeros(3), matrix, np.array(distortion[:4])
        )

    pixels, _, _ = project(POINTS, np.array(INTRINSICS[model]), model)

    np.testing.assert_allclose(pixels, expected.reshape(-1, 2), atol=1e-8)


@pytest.mark.parametrize("model", [0, 1])
def test_derivatives(model: int) -> None:
    """Move each input a little and compare the change of the pixels with the derivative."""
    step = 1e-6
    intrinsics = np.array(INTRINSICS[model], dtype=float)
    _, by_point, by_intrinsics = project(POINTS, intrinsics, model)

    for i in range(3):
        shift = step * np.eye(3)[i]
        after, before = project(POINTS + shift, intrinsics, model)[0], project(POINTS - shift, intrinsics, model)[0]
        numeric = (after - before) / (2 * step)
        np.testing.assert_allclose(by_point[:, :, i], numeric, atol=1e-3)
    for i in range(9):
        shift = step * np.eye(9)[i]
        after, before = project(POINTS, intrinsics + shift, model)[0], project(POINTS, intrinsics - shift, model)[0]
        numeric = (after - before) / (2 * step)
        np.testing.assert_allclose(by_intrinsics[:, :, i], numeric, atol=1e-3)
