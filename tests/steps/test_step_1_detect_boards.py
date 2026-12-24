"""Tests of the board detection on generated images."""
from __future__ import annotations

# === Standard Libraries ===
from pathlib import Path

# === Third-Party Libraries ===
import cv2
import numpy as np
import pytest

# === Local ===
from mc_calib.config import CalibrationConfig
from mc_calib.models.calibration_data import CalibrationData
from mc_calib.steps.step_1_detect_boards import detect_boards
from tests.synthetic import make_config


SQUARE = 100        # pixels
BORDER = 150        # white pixels around the board


@pytest.mark.parametrize("refine_corner, tolerance", [(0, 0.1), (1, 0.02)])
def test_corner_positions(tmp_path: Path, refine_corner: int, tolerance: float) -> None:
    """
    The corners of a generated board are found at the right place.

    If it fails by 0.5 pixel, this version of OpenCV needs another OPENCV_CORNER_SHIFT.
    """
    config = CalibrationConfig.load(make_config(
        tmp_path, nb_cameras=1, nb_boards=2, refine_corner=refine_corner, keypoints_path="None",
    ))
    data = CalibrationData.from_config(config)
    (config.images_path / "cam_0").mkdir()
    for board in data.boards.values():
        image = board.charuco.generateImage((6 * SQUARE, 6 * SQUARE), marginSize=0)
        image = cv2.copyMakeBorder(image, BORDER, BORDER, BORDER, BORDER, cv2.BORDER_CONSTANT, value=255)
        cv2.imwrite(str(config.images_path / "cam_0" / f"{board.board_id}.png"), cv2.GaussianBlur(image, (0, 0), 1))

    detect_boards(data)

    assert [(obs.frame_id, obs.board_id) for obs in data.observations] == [(0, 0), (1, 1)]
    for obs in data.observations:
        assert len(obs.corner_ids) == 25
        board = data.boards[obs.board_id]
        # Corner 0 is one square away from the edge of the board. Edges are between two pixels, so at x.5
        expected = board.points_3d[obs.corner_ids, :2] / board.square_size * SQUARE + SQUARE + BORDER - 0.5
        np.testing.assert_allclose(obs.points_2d, expected, atol=tolerance)
