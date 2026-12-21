"""
Result Files
============

Saves the results and loads the files that can be reused as input (detected corners, intrinsics).
The format is the same as in the C++ version, so the old scripts can read these files.
"""
from __future__ import annotations

# === Standard Libraries ===
import logging
from collections import defaultdict
from pathlib import Path

# === Third-Party Libraries ===
import numpy as np

# === Local ===
from mc_calib.errors import CalibrationError
from mc_calib.files.yaml_file import read_yaml, write_yaml
from mc_calib.geometry.poses import invert_pose, pose_to_vector, transform_points
from mc_calib.models.board import BoardObservation
from mc_calib.models.calibration_data import CalibrationData


__all__ = [
    "load_intrinsics",
    "load_keypoints",
    "save_board_poses",
    "save_cameras",
    "save_keypoints",
    "save_object_poses",
    "save_objects",
    "save_reprojection_errors",
]

log = logging.getLogger(__name__)


# --- Input files ---

def load_intrinsics(data: CalibrationData, path: Path) -> None:
    """
    Load the intrinsics of all cameras.

    Args:
        data: Calibration data, its cameras are updated
        path: File in the format of `calibrated_cameras_data.yml`
    """
    content = read_yaml(path)
    for camera in data.cameras.values():
        if camera.name not in content:
            raise CalibrationError(f"Camera \"{camera.name}\" not found in {path}")
        camera.set_intrinsics(content[camera.name]["camera_matrix"], content[camera.name]["distortion_vector"])


def load_keypoints(data: CalibrationData, path: Path) -> None:
    """
    Load corners that were detected before.

    Args:
        data: Calibration data, its observations and image sizes are updated
        path: Path to `detected_keypoints_data.yml`
    """
    content = read_yaml(path)
    for camera in data.cameras.values():
        if camera.name not in content:
            raise CalibrationError(f"Camera \"{camera.name}\" not found in {path}")
        detections = content[camera.name]
        camera.image_size = detections["img_width"], detections["img_height"]
        for frame_id, image_path, board_id, points, corner_ids in zip(
            detections["frame_idxs"], detections["frame_paths"], detections["board_idxs"],
            detections["pts_2d"], detections["charuco_idxs"],
        ):
            # The dataset could be moved, so take only the name of the image
            image_path = data.config.root_path / camera.name / Path(image_path).name
            points_2d = np.array(points, dtype=float).reshape(-1, 2)
            data.observations.append(BoardObservation(
                camera.camera_id, frame_id, board_id, points_2d, np.array(corner_ids, dtype=int), image_path
            ))


# --- Output files ---

def save_keypoints(data: CalibrationData, path: Path) -> None:
    """Save the detected corners, they can be reused with "keypoints_path" to skip the detection."""
    content = {"nb_camera": len(data.cameras)}
    for camera in data.cameras.values():
        observations = [obs for obs in data.observations if obs.camera_id == camera.camera_id]
        content[camera.name] = {
            "img_width": camera.image_size[0],
            "img_height": camera.image_size[1],
            "frame_idxs": [obs.frame_id for obs in observations],
            "frame_paths": [str(obs.image_path) for obs in observations],
            "board_idxs": [obs.board_id for obs in observations],
            "pts_2d": [obs.points_2d.ravel().tolist() for obs in observations],
            "charuco_idxs": [obs.corner_ids.tolist() for obs in observations],
        }
    write_yaml(path, content)


def save_cameras(data: CalibrationData, path: Path) -> None:
    """Save the intrinsics and poses of the cameras. Only the first camera group is saved."""
    group = data.groups[0]
    content = {"nb_camera": len(data.cameras)}
    for camera_id, camera_from_group in group.camera_poses.items():
        camera = data.cameras[camera_id]
        content[camera.name] = {
            "camera_matrix": camera.camera_matrix,
            "distortion_vector": camera.distortion[None],
            "distortion_type": camera.distortion_model,
            "camera_group": group.group_id,
            "img_width": camera.image_size[0],
            "img_height": camera.image_size[1],
            "camera_pose_matrix": invert_pose(camera_from_group),
        }
    write_yaml(path, content)

    for camera in data.cameras.values():
        if camera.camera_id not in group.camera_poses:
            log.warning("%s is not in the results: it could not be linked to the first camera group", camera.name)


def save_objects(data: CalibrationData, path: Path) -> None:
    """Save the 3D corners of the objects. Rows of the matrix: x, y, z, board id, corner id."""
    content = {}
    for obj in data.objects.values():
        corners = []
        for board_id, object_from_board in obj.board_poses.items():
            points = transform_points(object_from_board, data.boards[board_id].points_3d)
            corner_ids = np.arange(len(points))
            corners.append(np.column_stack([points, np.full(len(points), board_id), corner_ids]))
        content[f"object_{obj.object_id}"] = {"points": np.concatenate(corners).T.astype(np.float32)}
    write_yaml(path, content)


def save_object_poses(data: CalibrationData, path: Path) -> None:
    """Save the pose of each object in each camera and frame: 6 x N matrix, rotation vector and translation."""
    poses = {}  # (camera id, frame id, object id) -> 6 numbers
    for obs in data.observations:
        object_id = data.object_of_board(obs.board_id).object_id
        for group in data.groups.values():
            if obs.camera_id in group.camera_poses and (obs.frame_id, object_id) in group.object_poses:
                camera_from_object = group.camera_poses[obs.camera_id] @ group.object_poses[obs.frame_id, object_id]
                poses[obs.camera_id, obs.frame_id, object_id] = pose_to_vector(camera_from_object)
    write_yaml(path, {
        f"object_{object_id}": {"poses": np.array([poses[key] for key in sorted(poses) if key[2] == object_id]).T}
        for object_id in data.objects
    })


def save_board_poses(data: CalibrationData, path: Path) -> None:
    """Save the pose of each board in each camera and frame, as found in step 2."""
    with path.open("w", encoding="utf-8") as file:
        file.write("# CameraName BoardID FrameID Rotation(3x3) Translation(3x1)\n")
        for obs in data.observations:
            values = [*obs.camera_from_board[:3, :3].ravel(), *obs.camera_from_board[:3, 3]]
            numbers = " ".join(f"{value:.9g}" for value in values)
            file.write(f"{data.cameras[obs.camera_id].name} {obs.board_id} {obs.frame_id} {numbers}\n")


def save_reprojection_errors(data: CalibrationData, path: Path) -> dict[tuple[int, int, int], float]:
    """
    Save the distance between the projected and detected position of each corner.

    Args:
        data: Calibration data after all steps
        path: Where to save

    Returns:
        Mean error in pixels of each object in each image: (frame id, camera id, object id) -> error
    """
    content = {"nb_camera_group": len(data.groups)}
    mean_errors = {}
    for group in data.groups.values():
        errors = defaultdict(list)  # (frame id, camera id, object id) -> errors of all corners
        for obs in data.observations:
            if obs.camera_id not in group.camera_poses:
                continue
            projected = data.project_observation(group, obs)
            if projected is not None:
                object_id = data.object_of_board(obs.board_id).object_id
                distances = np.linalg.norm(projected - obs.points_2d, axis=1)
                errors[obs.frame_id, obs.camera_id, object_id].append(distances)
        mean_errors.update({key: float(np.mean(np.concatenate(distances))) for key, distances in errors.items()})

        # --- Write: group -> frame -> camera ---
        frames = defaultdict(lambda: defaultdict(list))
        for (frame_id, camera_id, _), distances in sorted(errors.items()):
            frames[frame_id][data.cameras[camera_id].name] += distances
        group_content = {}
        for frame_id, errors_of_camera in frames.items():
            frame_content = {}
            for name, distances in errors_of_camera.items():
                error_list = np.concatenate(distances).astype(np.float32)[:, None]
                frame_content[name] = {"nb_pts": len(error_list), "error_list": error_list}
            group_content[f"frame_{frame_id}"] = {**frame_content, "camera_list": list(errors_of_camera)}
        group_content["frame_list"] = np.array(list(frames), dtype=np.int32)[:, None]
        content[f"camera_group_{group.group_id}"] = group_content

    write_yaml(path, content)
    return mean_errors
