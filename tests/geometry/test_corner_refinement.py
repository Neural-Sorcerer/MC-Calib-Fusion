"""Tests of the corner refinement."""
from __future__ import annotations

# === Third-Party Libraries ===
import cv2
import numpy as np

# === Local ===
from mc_calib.geometry.corner_refinement import refine_corners


def draw_corner(x: float, y: float, scale: int = 16) -> np.ndarray:
    """Draw a chessboard corner with its center at (x, y): draw a big image and make it smaller."""
    cols, rows = np.meshgrid(np.arange(60 * scale), np.arange(60 * scale))
    # Integer coordinates are the centers of the pixels
    is_white = ((cols + 0.5) / scale - 0.5 < x) == ((rows + 0.5) / scale - 0.5 < y)
    big_image = np.where(is_white, 220, 30).astype(np.uint8)
    return cv2.resize(big_image, (60, 60), interpolation=cv2.INTER_AREA)


def test_refine_corners() -> None:
    """The corner is found between the pixels."""
    expected = np.array([[30.3, 28.7]])
    corners, is_refined = refine_corners(draw_corner(*expected[0]), expected + [[0.6, -0.5]])
    assert is_refined.all()
    np.testing.assert_allclose(corners, expected, atol=0.02)


def test_bad_corners_do_not_stop_the_others() -> None:
    """No saddle in a flat area and near the border. The good corner after them is still refined."""
    image = draw_corner(30, 30)
    corners, is_refined = refine_corners(image, np.array([[12.0, 12.0], [2.0, 2.0], [30.5, 30.5]]))
    assert is_refined.tolist() == [False, False, True]
    np.testing.assert_allclose(corners[2], [30, 30], atol=0.02)
