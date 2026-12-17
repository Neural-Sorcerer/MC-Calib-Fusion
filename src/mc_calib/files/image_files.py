"""
Image Files
===========

Finds the images of all cameras. Images with the same name were taken at the same time, they are one frame.
"""
from __future__ import annotations

# === Standard Libraries ===
import logging
from collections import Counter
from pathlib import Path

# === Local ===
from mc_calib.errors import CalibrationError


__all__ = ["NB_THREADS", "match_frames_by_name"]

log = logging.getLogger(__name__)

# Number of images processed at the same time. More is faster, but needs more memory (about 1 GB for 4)
NB_THREADS = 4
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".jp2", ".tif", ".tiff"}


def match_frames_by_name(camera_dirs: list[Path]) -> list[dict[int, Path]]:
    """
    Match the images of all cameras by name, the extension doesn't matter.

    The frame index is the position of the name in the sorted list of all names.
    If a camera has no image for a frame, only this camera is skipped in this frame.

    Args:
        camera_dirs: Image folder of each camera

    Returns:
        For each camera: frame index -> image path

    Raises:
        CalibrationError: If a folder is missing or empty, or a camera has no common frames with the others
    """
    images = [_list_images(camera_dir) for camera_dir in camera_dirs]
    nb_cameras_per_name = Counter(name for camera_images in images for name in camera_images)
    all_names = sorted(nb_cameras_per_name)

    frames = []
    for camera_dir, camera_images in zip(camera_dirs, images):
        if len(camera_dirs) > 1 and all(nb_cameras_per_name[name] == 1 for name in camera_images):
            raise CalibrationError(f"No image in {camera_dir} has the same name as an image of another camera")

        missing = [name for name in all_names if name not in camera_images]
        if missing:
            log.warning(
                "%s has no image for %d of %d frames, the camera is skipped in them: %s%s",
                camera_dir, len(missing), len(all_names), " ".join(missing[:10]), " ..." if len(missing) > 10 else "",
            )
        frames.append({i: camera_images[name] for i, name in enumerate(all_names) if name in camera_images})
    return frames


def _list_images(camera_dir: Path) -> dict[str, Path]:
    """Return the images of one camera: name without extension -> path. Subfolders are not searched."""
    if not camera_dir.is_dir():
        raise CalibrationError(f"Camera folder doesn't exist: {camera_dir}")

    images: dict[str, Path] = {}
    for path in sorted(camera_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if path.stem in images:
            raise CalibrationError(f"Two images with the same name: {images[path.stem]} and {path}")
        images[path.stem] = path

    if not images:
        raise CalibrationError(f"No images in {camera_dir}")
    return images
