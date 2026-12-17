"""Tests of the graph."""
from __future__ import annotations

# === Third-Party Libraries ===
import numpy as np

# === Local ===
from mc_calib.geometry.graph import link_by_relative_poses
from mc_calib.geometry.poses import invert_pose, make_pose


def test_link_by_relative_poses() -> None:
    """0-1-2 are linked in a chain, 3 is alone. The pose of 2 goes through 1."""
    pose01 = make_pose(np.array([0, 0.5, 0]), [1, 0, 0])
    pose12 = make_pose(np.array([0.3, 0, 0]), [0, 1, 0])
    relative_poses = {
        (0, 1): [pose01] * 3, (1, 0): [invert_pose(pose01)] * 3,
        (1, 2): [pose12] * 2, (2, 1): [invert_pose(pose12)] * 2,
    }

    groups = link_by_relative_poses([0, 1, 2, 3], relative_poses, quaternion_averaging=True)

    assert [sorted(group) for group in groups] == [[0, 1, 2], [3]]
    np.testing.assert_allclose(groups[0][0], np.eye(4), atol=1e-12)
    np.testing.assert_allclose(groups[0][2], pose01 @ pose12, atol=1e-12)


def test_shortest_path_prefers_frequent_pairs() -> None:
    """0-2 were seen together once (bad pose), 0-1 and 1-2 many times: the path through 1 is better."""
    good = make_pose(np.zeros(3), [1, 0, 0])
    bad = make_pose(np.zeros(3), [100, 0, 0])
    relative_poses = {
        (0, 1): [good] * 10, (1, 0): [invert_pose(good)] * 10,
        (1, 2): [good] * 10, (2, 1): [invert_pose(good)] * 10,
        (0, 2): [bad], (2, 0): [invert_pose(bad)],
    }

    groups = link_by_relative_poses([0, 1, 2], relative_poses, quaternion_averaging=True)

    np.testing.assert_allclose(groups[0][2][:3, 3], [2, 0, 0], atol=1e-12)
