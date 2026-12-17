"""Tests of the frame matching."""
from __future__ import annotations

# === Standard Libraries ===
from pathlib import Path

# === Third-Party Libraries ===
import pytest

# === Local ===
from mc_calib.errors import CalibrationError
from mc_calib.files.image_files import match_frames_by_name


def make_camera(folder: Path, names: list[str]) -> Path:
    """Create a folder with empty image files."""
    folder.mkdir()
    for name in names:
        (folder / name).touch()
    return folder


def test_missing_image_does_not_shift_frames(tmp_path: Path) -> None:
    """Camera 1 has no image "b", so its image "c" must still be frame 2. Other files are ignored."""
    cam0 = make_camera(tmp_path / "cam_0", ["a.png", "b.png", "c.png", "notes.txt"])
    cam1 = make_camera(tmp_path / "cam_1", ["a.JPG", "c.JPG"])

    frames = match_frames_by_name([cam0, cam1])

    assert {i: path.name for i, path in frames[0].items()} == {0: "a.png", 1: "b.png", 2: "c.png"}
    assert {i: path.name for i, path in frames[1].items()} == {0: "a.JPG", 2: "c.JPG"}


@pytest.mark.parametrize("names", [
    [],                     # no images
    ["a.png", "a.jpg"],     # two images of one frame
    ["x.png"],              # nothing in common with the other camera
])
def test_wrong_folder(tmp_path: Path, names: list[str]) -> None:
    """A clear error instead of a wrong calibration."""
    cam0 = make_camera(tmp_path / "cam_0", ["a.png", "b.png"])
    with pytest.raises(CalibrationError):
        match_frames_by_name([cam0, make_camera(tmp_path / "cam_1", names)])


def test_missing_folder(tmp_path: Path) -> None:
    """The camera folder doesn't exist."""
    with pytest.raises(CalibrationError):
        match_frames_by_name([tmp_path / "cam_0"])
