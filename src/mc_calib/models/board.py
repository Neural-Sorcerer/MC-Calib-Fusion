"""
Boards
======

`Board` is a printed ChArUco board, `BoardObservation` is this board seen in one image.
"""
from __future__ import annotations

# === Standard Libraries ===
from dataclasses import dataclass
from pathlib import Path

# === Third-Party Libraries ===
import cv2
import numpy as np

# === Local ===
from mc_calib.config import BoardsConfig


__all__ = ["Board", "BoardObservation", "create_charuco_boards"]

# All boards are printed with markers from this dictionary
DICTIONARY = cv2.aruco.DICT_6X6_1000


class Board:
    """A printed ChArUco board with its 3D corners."""

    def __init__(self, board_id: int, charuco: cv2.aruco.CharucoBoard, square_size: float) -> None:
        """
        Initialize the board.

        Args:
            board_id: Index of the board in the calibration
            charuco: OpenCV board, used for the detection
            square_size: Real size of one square
        """
        self.board_id = board_id
        self.charuco = charuco
        self.square_size = square_size

        # Corners between the squares, row by row. The board is flat: z = 0
        squares_x, squares_y = charuco.getChessboardSize()
        grid_y, grid_x = np.mgrid[0:squares_y - 1, 0:squares_x - 1]
        self.points_3d = np.stack([grid_x.ravel(), grid_y.ravel(), np.zeros(grid_x.size)], axis=1) * square_size


@dataclass
class BoardObservation:
    """One board seen by one camera in one frame."""

    camera_id: int
    frame_id: int
    board_id: int
    points_2d: np.ndarray                           # (N, 2) detected corners in pixels
    corner_ids: np.ndarray                          # (N,) index of each corner in Board.points_3d
    image_path: Path
    camera_from_board: np.ndarray | None = None     # 4x4 pose, known after the intrinsic calibration


def create_charuco_boards(config: BoardsConfig) -> list[cv2.aruco.CharucoBoard]:
    """
    Create the OpenCV boards of all patterns.

    Args:
        config: Layout of the boards

    Returns:
        One board per pattern. Marker numbers continue from board to board, so each marker is unique
    """
    dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARY)
    charuco_boards = []
    first_marker = 0
    for pattern in range(max(config.used_patterns) + 1):
        size = config.squares_x[pattern], config.squares_y[pattern]
        nb_markers = size[0] * size[1] // 2
        marker_ids = np.arange(first_marker, first_marker + nb_markers)
        charuco_boards.append(
            cv2.aruco.CharucoBoard(size, config.length_square, config.length_marker, dictionary, marker_ids)
        )
        first_marker += nb_markers
    return charuco_boards
