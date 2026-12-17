"""
Camera Group
============

Cameras with known relative poses form one group.
"""
from __future__ import annotations

# === Standard Libraries ===
from dataclasses import dataclass, field

# === Third-Party Libraries ===
import numpy as np


__all__ = ["CameraGroup"]


@dataclass
class CameraGroup:
    """Cameras linked to each other. The camera with the smallest index is the origin of the group."""

    group_id: int
    camera_poses: dict[int, np.ndarray]  # camera id -> 4x4 pose camera_from_group

    # (frame id, object id) -> 4x4 pose group_from_object
    object_poses: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)

    @property
    def ref_camera_id(self) -> int:
        """Camera that is the origin of the group."""
        return min(self.camera_poses)
