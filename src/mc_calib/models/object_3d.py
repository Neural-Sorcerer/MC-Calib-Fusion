"""
3D Object
=========

Boards that are fixed to each other form one rigid 3D object.
"""
from __future__ import annotations

# === Standard Libraries ===
from dataclasses import dataclass

# === Third-Party Libraries ===
import numpy as np


__all__ = ["Object3D"]


@dataclass
class Object3D:
    """A rigid set of boards. The board with the smallest index is the origin of the object."""

    object_id: int
    board_poses: dict[int, np.ndarray]  # board id -> 4x4 pose object_from_board

    @property
    def ref_board_id(self) -> int:
        """Board that is the origin of the object."""
        return min(self.board_poses)
