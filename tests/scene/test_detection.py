"""Tests of the TV patterns: what is shown on the screen is detected where the 3D points of the TV project."""
from __future__ import annotations

# === Standard Libraries ===
from dataclasses import replace
from pathlib import Path

# === Third-Party Libraries ===
import cv2
import numpy as np
import pytest

# === Local ===
from mc_calib.geometry.poses import make_pose
from mc_calib.scene import detection
from mc_calib.scene.targets import tv_pattern_image, tv_pattern_name, tv_points
from tests.scene.scene_synthetic import TVS, make_scene_config


CAMERA_MATRIX = np.array([[1400.0, 0, 1279.5], [0, 1400, 899.5], [0, 0, 1]])
IMAGE_SIZE = 2560, 1800


def render_tv(config, tv, pose: np.ndarray, background: np.ndarray | None = None) -> np.ndarray:
    """Show the pattern of a TV to a pinhole camera; pose is camera_from_tv."""
    # Screen pixel (center convention) -> TV coordinates in mm, the origin is the corner of the screen
    screen_to_tv = np.array([
        [tv.mm_per_px, 0, 0.5 * tv.mm_per_px],
        [0, tv.mm_per_px, 0.5 * tv.mm_per_px],
        [0, 0, 1],
    ])
    homography = CAMERA_MATRIX @ pose[:3][:, [0, 1, 3]] @ screen_to_tv
    image = cv2.warpPerspective(tv_pattern_image(config, tv), homography, IMAGE_SIZE, flags=cv2.INTER_AREA,
                                borderValue=90)
    if background is None:
        return image
    is_screen = cv2.warpPerspective(np.ones((tv.height_px, tv.width_px), np.uint8), homography, IMAGE_SIZE) > 0
    return np.where(is_screen, image, background)


def tv_pose(config, tv, rotation: list[float], x: float = 0.0) -> np.ndarray:
    """Return a pose camera_from_tv with the board center 1.9 m in front of the camera."""
    rotation = cv2.Rodrigues(np.array(rotation))[0]
    return make_pose(rotation, np.array([x, 0, 1900.0]) - rotation @ tv_points(config, tv).mean(axis=0))


@pytest.mark.parametrize("pattern", ["charuco", "checkerboard", "apriltag"])
@pytest.mark.parametrize("rotation", [[0.15, -0.3, 0.05], [0.1, 0.25, np.pi + 0.1]], ids=["upright", "upside_down"])
@pytest.mark.parametrize("squares", [(16, 9), (12, 7), (7, 4)], ids=["16x9", "12x7", "7x4"])
def test_points_are_detected_where_they_project(pattern: str, rotation: list[float], squares: tuple[int, int]) -> None:
    """
    The ids, the origin, the axes and the pixel convention of the detection match tv_points.

    12x7 and 7x4 squares leave white margins on the screen: the origin stays at the corner of the screen.
    """
    config = replace(make_scene_config(Path("unused"), pattern), num_square_width=squares[0],
                     num_square_height=squares[1])
    tv = TVS[0]
    pose = tv_pose(config, tv, rotation)
    gray = render_tv(config, tv, pose)

    if pattern == "checkerboard":
        found = [(tv.name, np.arange(len(board)), board) for board in detection._find_checkerboards(config, gray, 1)]
    else:
        found = [f for f in detection._detect_targets(config, gray) if f[0] == tv.name]
    assert len(found) == 1
    _, ids, pixels = found[0]

    expected = cv2.projectPoints(tv_points(config, tv)[ids], cv2.Rodrigues(pose[:3, :3])[0], pose[:3, 3],
                                 CAMERA_MATRIX, None)[0][:, 0]
    assert len(ids) == len(tv_points(config, tv))
    assert np.abs(np.mean(pixels - expected, axis=0)).max() < 0.1   # no shift: same pixel convention
    assert np.linalg.norm(pixels - expected, axis=1).max() < 1.0


@pytest.mark.parametrize("pattern, name", [
    ("charuco", "tv_1_charuco_7x4_5X5_1000_board2"),
    ("checkerboard", "tv_1_checkerboard_7x4"),
    ("apriltag", "tv_1_apriltag_7x4_APRILTAG_36h11_board2"),
])
def test_pattern_name_has_the_specs_of_the_image(pattern: str, name: str) -> None:
    """The file name tells the squares, the dictionary and the board."""
    config = replace(make_scene_config(Path("unused"), pattern), num_square_width=7, num_square_height=4)
    assert tv_pattern_name(config, TVS[0]) == name


def test_several_checkerboards_in_one_image() -> None:
    """Each TV with a whole checkerboard is found once."""
    config = make_scene_config(Path("unused"), "checkerboard")
    tv = replace(TVS[0], width_mm=720, height_mm=405)   # two small screens side by side
    gray = render_tv(config, tv, tv_pose(config, tv, [0.1, 0.2, 0.0], x=-450))
    gray = render_tv(config, tv, tv_pose(config, tv, [0.1, -0.2, 0.0], x=450), background=gray)

    boards = detection._find_checkerboards(config, gray, 3)
    assert len(boards) == 2
    centers_x = sorted(board[:, 0].mean() for board in boards)
    assert centers_x[0] < IMAGE_SIZE[0] / 2 < centers_x[1]


def test_half_size_search_keeps_the_pixel_convention() -> None:
    """A board found at half size is put back in full-size pixels without the half pixel shift of `/ scale`."""
    config = make_scene_config(Path("unused"), "checkerboard")
    tv = TVS[0]
    pose = tv_pose(config, tv, [0.15, -0.3, 0.05])
    gray = render_tv(config, tv, pose)
    expected = cv2.projectPoints(tv_points(config, tv), cv2.Rodrigues(pose[:3, :3])[0], pose[:3, 3],
                                 CAMERA_MATRIX, None)[0][:, 0]

    half = detection._find_one_checkerboard(config, gray, 0.5)
    refined = detection._refine_checkerboard(config, gray, half)
    for corners, max_shift in [(half, 0.1), (refined, 0.05)]:
        nearest = np.linalg.norm(corners[:, None] - expected[None], axis=2).argmin(axis=1)
        assert np.abs(np.mean(corners - expected[nearest], axis=0)).max() < max_shift
    assert np.median(np.linalg.norm(refined - expected[nearest], axis=1)) < 0.1
