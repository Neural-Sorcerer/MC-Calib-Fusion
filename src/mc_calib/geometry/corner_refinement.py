"""
Corner Refinement
=================

Makes the detected corners more precise than one pixel.

Around a chessboard corner the brightness looks like a saddle: it goes up along one diagonal and down along the other.
We fit this surface and take its center as the corner.

Reference: "Deltille Grids for Geometric Camera Calibration", H. Ha et al., ICCV 2017.
"""
from __future__ import annotations

# === Third-Party Libraries ===
import cv2
import numpy as np


__all__ = ["refine_corners"]

HALF_WINDOW = 5             # the surface is fitted in a window of 11x11 pixels
MAX_ITERATIONS = 20
MAX_SHIFT = 1.0             # pixels, if a corner moves further it is not refined
CONVERGENCE_SHIFT = 0.001   # pixels, stop when a corner moves less
MIN_CONTRAST = 1 / 255


def refine_corners(gray_image: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Refine corners with a saddle surface.

    Args:
        gray_image: Grayscale image
        corners: (N, 2) detected corners

    Returns:
        (N, 2) refined corners and (N,) bool mask, False for corners without a clear saddle (blurred, covered, ...)
    """
    # --- Window around a corner: closer pixels are more important when we blur the image ---
    offset_y, offset_x = np.mgrid[-HALF_WINDOW:HALF_WINDOW + 1, -HALF_WINDOW:HALF_WINDOW + 1]
    cone = np.maximum(0, HALF_WINDOW + 1 - np.hypot(offset_x, offset_y))
    smooth_image = cv2.filter2D(gray_image, cv2.CV_64F, cone / cone.sum())
    offset_x, offset_y = offset_x[cone > 0], offset_y[cone > 0]

    # --- Surface: a*x^2 + b*y^2 + c*x*y + d*y + e*x + f. The same matrix fits it for all corners ---
    terms = [offset_x**2, offset_y**2, offset_x * offset_y, offset_y, offset_x, np.ones(len(offset_x))]
    fit_surface = np.linalg.pinv(np.stack(terms, axis=1))

    height, width = gray_image.shape
    refined = corners.astype(float)
    is_converged = np.zeros(len(corners), dtype=bool)
    active = np.arange(len(corners))  # corners that still move
    for _ in range(MAX_ITERATIONS):
        # Skip corners that are too close to the image border
        x, y = refined[active].T
        margin = HALF_WINDOW + 1
        is_inside = (x > margin) & (x < width - margin - 1) & (y > margin) & (y < height - margin - 1)
        active = active[is_inside]
        if len(active) == 0:
            break

        # Brightness around each corner, between the pixels (bilinear interpolation)
        corner_x, corner_y = refined[active].T
        x0, y0 = corner_x.astype(int), corner_y.astype(int)
        wx, wy = (corner_x - x0)[:, None], (corner_y - y0)[:, None]
        rows, cols = y0[:, None] + offset_y, x0[:, None] + offset_x
        window = (
            smooth_image[rows, cols] * (1 - wx) * (1 - wy) + smooth_image[rows, cols + 1] * wx * (1 - wy)
            + smooth_image[rows + 1, cols] * (1 - wx) * wy + smooth_image[rows + 1, cols + 1] * wx * wy
        )

        # Fit the surfaces and keep only saddles
        a, b, c, d, e, _ = fit_surface @ window.T
        determinant = 4 * a * b - c * c
        is_saddle = (determinant < 0) & (np.ptp(window, axis=1) > MIN_CONTRAST)
        active = active[is_saddle]
        a, b, c, d, e, determinant = (values[is_saddle] for values in (a, b, c, d, e, determinant))

        # Move to the center of the saddle
        shift = np.stack([(c * d - 2 * b * e) / determinant, (c * e - 2 * a * d) / determinant], axis=1)
        refined[active] += shift
        is_done = np.all(np.abs(shift) < CONVERGENCE_SHIFT, axis=1)
        is_converged[active[is_done]] = True
        is_near = np.all(np.abs(refined[active] - corners[active]) <= MAX_SHIFT, axis=1)
        active = active[~is_done & is_near]

    return refined, is_converged
