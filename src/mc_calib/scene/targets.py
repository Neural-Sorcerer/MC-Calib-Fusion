"""
Targets
=======

The TVs and the wall markers as rigid sets of 3D points, and the images shown on the TVs.

TV coordinates: origin at the top-left corner of the screen (not of the board), x right, y down, z into the screen, mm.
Marker coordinates: origin at the center of the black square, x right, y down, z into the wall, mm.
"""
from __future__ import annotations

# === Standard Libraries ===
from dataclasses import dataclass

# === Third-Party Libraries ===
import cv2
import numpy as np

# === Local ===
from mc_calib.scene.config import APRILTAG, CHARUCO, MarkerConfig, SceneConfig, TvConfig, get_dictionary


__all__ = [
    "MARKER",
    "TV",
    "Target",
    "all_targets",
    "board_layout",
    "charuco_board",
    "marker_name",
    "square_size_mm",
    "tv_pattern_image",
    "tv_pattern_name",
    "tv_points",
]

TV, MARKER = "tv", "marker"
APRILTAG_SIZE = 0.8     # largest share of the square taken by a tag, the rest is the white border between tags

# Corners of a marker in the order of the OpenCV detector: top-left, top-right, bottom-right, bottom-left
UNIT_SQUARE = np.array([[-0.5, -0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0], [-0.5, 0.5, 0]])


@dataclass(frozen=True)
class Target:
    """A TV or a wall marker: its points in its own coordinates, the row is the point id."""

    name: str
    kind: str                   # TV or MARKER
    points: np.ndarray          # (N, 3) mm


def marker_name(dictionary: str, marker_id: int) -> str:
    """Return the name of a wall marker, for example marker_apriltag_25h9_3."""
    return f"marker_{dictionary[len('DICT_'):].lower()}_{marker_id}"


def board_layout(config: SceneConfig, tv: TvConfig) -> tuple[int, int, int]:
    """
    Return the size of one square and the white margin left and above the board, in screen pixels.

    The squares are as large as possible, the board is centered on the screen (same as checker.py).
    """
    square_px = min(tv.width_px // config.num_square_width, tv.height_px // config.num_square_height)
    margin_x = (tv.width_px - config.num_square_width * square_px) // 2
    margin_y = (tv.height_px - config.num_square_height * square_px) // 2
    return square_px, margin_x, margin_y


def square_size_mm(config: SceneConfig, tv: TvConfig) -> float:
    """Return the side of one square of the board on this TV in mm."""
    return board_layout(config, tv)[0] * tv.mm_per_px


def tv_points(config: SceneConfig, tv: TvConfig) -> np.ndarray:
    """
    Return the 3D points of the board on a TV. The origin is the corner of the screen, whatever margins the board has.

    ChArUco and checkerboard: the inner corners row by row from the top-left, the same ids as OpenCV ChArUco.
    AprilTag: the 4 corners of each tag, tag k has the points 4k...4k+3, the tags go row by row from the top-left.
    """
    nb_x, nb_y = config.num_square_width, config.num_square_height
    square_px, margin_x, margin_y = board_layout(config, tv)
    margin = np.array([margin_x, margin_y]) * tv.mm_per_px
    if config.tv_pattern != APRILTAG:
        grid = np.stack(np.meshgrid(np.arange(1, nb_x), np.arange(1, nb_y)), axis=-1).reshape(-1, 2)
        return np.column_stack([margin + grid * square_px * tv.mm_per_px, np.zeros(len(grid))])

    tag_px, offset_px = _apriltag_size_px(config, square_px), _apriltag_offset_px(config, square_px)
    cells = np.stack(np.meshgrid(np.arange(nb_x), np.arange(nb_y)), axis=-1).reshape(-1, 2)
    centers_px = cells * square_px + offset_px + tag_px / 2
    centers = np.column_stack([margin + centers_px * tv.mm_per_px, np.zeros(len(cells))])
    return (centers[:, None] + UNIT_SQUARE * tag_px * tv.mm_per_px).reshape(-1, 3)


def all_targets(config: SceneConfig) -> dict[str, Target]:
    """Return all TVs and wall markers of the config by name."""
    targets = {tv.name: Target(tv.name, TV, tv_points(config, tv)) for tv in config.tvs}
    for markers in config.markers:
        for marker_id in markers.ids:
            name = marker_name(markers.dictionary, marker_id)
            targets[name] = Target(name, MARKER, UNIT_SQUARE * markers.size_mm)
    return targets


def marker_config(config: SceneConfig, name: str) -> MarkerConfig:
    """Return the config of the markers group of a wall marker."""
    return next(m for m in config.markers for i in m.ids if marker_name(m.dictionary, i) == name)


def charuco_board(config: SceneConfig, tv: TvConfig) -> cv2.aruco.CharucoBoard:
    """Return the ChArUco board of a TV. Board k uses the marker ids (k - 1) * n ... k * n - 1 (as checker.py)."""
    nb_markers = config.nb_tv_ids_per_board
    return cv2.aruco.CharucoBoard(
        (config.num_square_width, config.num_square_height), 1.0, config.charuco_marker_ratio,
        get_dictionary(config.charuco_dictionary), np.arange((tv.board - 1) * nb_markers, tv.board * nb_markers),
    )


def tv_pattern_name(config: SceneConfig, tv: TvConfig) -> str:
    """
    Return the image name of a TV with its specs, for example tv_1_charuco_16x9_5X5_1000_board3.

    Squares in x and y, dictionary and board (a checkerboard has neither, it is the same on all TVs).
    """
    name = f"{tv.name}_{config.tv_pattern}_{config.num_square_width}x{config.num_square_height}"
    if config.tv_dictionary:
        name += f"_{config.tv_dictionary[len('DICT_'):]}_board{tv.board}"
    return name


def tv_pattern_image(config: SceneConfig, tv: TvConfig) -> np.ndarray:
    """
    Return the image to show full screen on a TV.

    ChArUco and checkerboard are the same as in checker.py: top-left square white, white margins around the board.
    """
    square_px, margin_x, margin_y = board_layout(config, tv)
    nb_x, nb_y = config.num_square_width, config.num_square_height
    board_size = nb_x * square_px, nb_y * square_px

    if config.tv_pattern == CHARUCO:
        # Same as checker.py: marker size in pixels rounded down, 1 bit black border
        board = cv2.aruco.CharucoBoard(
            (nb_x, nb_y), square_px, int(square_px * config.charuco_marker_ratio),
            get_dictionary(config.charuco_dictionary), charuco_board(config, tv).getIds(),
        )
        image = board.generateImage(board_size, marginSize=0, borderBits=1)
    elif config.tv_pattern == APRILTAG:
        image = np.full(board_size[::-1], 255, np.uint8)
        dictionary = get_dictionary(config.apriltag_dictionary)
        tag_px, offset = _apriltag_size_px(config, square_px), _apriltag_offset_px(config, square_px)
        first_id = (tv.board - 1) * config.nb_tv_ids_per_board
        for k in range(nb_x * nb_y):
            x, y = (k % nb_x) * square_px + offset, (k // nb_x) * square_px + offset
            image[y:y + tag_px, x:x + tag_px] = cv2.aruco.generateImageMarker(dictionary, first_id + k, tag_px, 1)
    else:
        is_white = (np.add.outer(np.arange(nb_y), np.arange(nb_x)) % 2) == 0
        image = np.kron(is_white, np.ones((square_px, square_px))).astype(np.uint8) * 255

    return cv2.copyMakeBorder(
        image, margin_y, tv.height_px - board_size[1] - margin_y, margin_x, tv.width_px - board_size[0] - margin_x,
        cv2.BORDER_CONSTANT, value=255,
    )


def _apriltag_size_px(config: SceneConfig, square_px: int) -> int:
    """Return the tag side in screen pixels: a whole number of pixels per bit, so the tag image is sharp."""
    nb_bits = get_dictionary(config.apriltag_dictionary).markerSize + 2    # with the black border
    return int(APRILTAG_SIZE * square_px) // nb_bits * nb_bits


def _apriltag_offset_px(config: SceneConfig, square_px: int) -> int:
    """Return the white space left and above a tag inside its square, in screen pixels."""
    return (square_px - _apriltag_size_px(config, square_px)) // 2
