"""
Synthetic Scene
===============

Three cameras in front of three TVs and two wall markers, with known poses. The detections are projections.
"""
from __future__ import annotations

# === Standard Libraries ===
from pathlib import Path

# === Third-Party Libraries ===
import numpy as np

# === Local ===
from mc_calib.files.yaml_file import write_yaml
from mc_calib.geometry.poses import make_pose, transform_points
from mc_calib.models.camera import Camera
from mc_calib.scene.config import MarkerConfig, SceneConfig, TvConfig
from mc_calib.scene.detection import CHECKERBOARD_TARGET, Sighting
from mc_calib.scene.rig import RigCamera
from mc_calib.scene.targets import TV, all_targets
from tests.synthetic import rotation_y


__all__ = ["IMAGE_SIZE", "make_cameras", "make_scene_config", "simulate_sightings", "target_poses", "write_calibration"]

IMAGE_SIZE = 1920, 1200
INTRINSICS = [
    [1100, 1100, 960, 600, -0.05, 0.02, 0.0, 0.0, 0.0],     # Brown
    [600, 600, 955, 605, 0.05, -0.01, 0.002, -0.001, 0.0],  # Kannala
    [1000, 1000, 965, 595, -0.02, 0.01, 0.0, 0.0, 0.0],     # Brown
]
TVS = [
    TvConfig("tv_1", "small TV on the left", 2, 1920, 1080, 1440, 810),
    TvConfig("tv_2", "big TV in the middle", 1, 1920, 1080, 1680, 945),
    TvConfig("tv_3", "small TV on the right", 3, 1920, 1080, 1440, 810),
]
MARKERS = (MarkerConfig("DICT_APRILTAG_25h9", (3, 4), 160, "wall"),)


def make_scene_config(
    calibration_path: Path,
    tv_pattern: str = "charuco",
    tv_x_order: str = "increasing",
) -> SceneConfig:
    """Return the config of the synthetic scene."""
    return SceneConfig(
        calibration_path=calibration_path, images_path=None, save_path=calibration_path.parent, max_frames=3,
        tv_pattern=tv_pattern, num_square_width=16, num_square_height=9,
        charuco_dictionary="DICT_5X5_1000", charuco_marker_ratio=0.75, apriltag_dictionary="DICT_APRILTAG_36h11",
        tvs=tuple(TVS), tv_x_order=tv_x_order, markers=MARKERS, at_distance_mm=3000, warn_mm=8, fail_mm=12,
    )


def make_cameras() -> dict[str, RigCamera]:
    """Return 3 cameras side by side, all looking at the TVs (z forward). cam_0 is the origin."""
    cameras = {}
    for i, (x, yaw) in enumerate([(0, 0), (-700, 8), (700, -8)]):
        camera = Camera(i, f"cam_{i}", 1 if i == 1 else 0)
        camera.intrinsics = np.array(INTRINSICS[i], dtype=float)
        camera.image_size = IMAGE_SIZE
        cameras[camera.name] = RigCamera(camera, make_pose(rotation_y(yaw), [x, 30 * i, 0]))
    return cameras


def target_poses(config: SceneConfig) -> dict[str, np.ndarray]:
    """Return the true ref_from_target poses: TVs in a row 3 m away, the markers on a wall further away."""
    poses = {}
    for tv, x, yaw in zip(TVS, [-1900, -840, 500], [25, 0, -25]):
        poses[tv.name] = make_pose(rotation_y(yaw), [x, -300, 3000 + abs(yaw) * 10])
    for k, name in enumerate(n for n, t in all_targets(config).items() if t.kind != TV):
        poses[name] = make_pose(rotation_y(5), [-300 + 400 * k, -900, 4500])
    return poses


def simulate_sightings(
    config: SceneConfig,
    cameras: dict[str, RigCamera],
    poses: dict[str, np.ndarray],
    noise_px: float = 0.1,
    seed: int = 0,
) -> list[Sighting]:
    """Project the targets into the cameras. With a checkerboard, only whole TV boards are seen and not named."""
    rng = np.random.default_rng(seed)
    sightings = []
    for name, target in all_targets(config).items():
        for rig_camera in cameras.values():
            pixels, is_front = rig_camera.project(transform_points(poses[name], target.points))
            is_visible = is_front & np.all((pixels > 0) & (pixels < IMAGE_SIZE), axis=1)
            is_board = target.kind == TV and config.tv_pattern == "checkerboard"
            if (is_board and not is_visible.all()) or is_visible.sum() < min(8, len(target.points)):
                continue
            ids = np.flatnonzero(is_visible)
            sightings.append(Sighting(
                rig_camera.name, CHECKERBOARD_TARGET if is_board else name, ids,
                pixels[ids] + rng.normal(0, noise_px, (len(ids), 2)), 3,
            ))
    return sightings


def write_calibration(path: Path, cameras: dict[str, RigCamera]) -> None:
    """Write the cameras in the format of calibrated_cameras_data.yml."""
    content = {"nb_camera": len(cameras)}
    for name, rig_camera in cameras.items():
        camera = rig_camera.camera
        content[name] = {
            "camera_matrix": camera.camera_matrix,
            "distortion_vector": camera.distortion[None],
            "distortion_type": camera.distortion_model,
            "camera_group": 0,
            "img_width": camera.image_size[0],
            "img_height": camera.image_size[1],
            "camera_pose_matrix": rig_camera.ref_from_camera,
        }
    write_yaml(path, content)
