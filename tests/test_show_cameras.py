"""
Show Cameras Tests
==================
"""
from __future__ import annotations

# === Standard Libraries ===
import json
import re

# === Third-Party Libraries ===
import numpy as np

# === Local ===
from python_utils.show_cameras import make_page


def test_page_has_all_cameras_and_needs_no_other_files() -> None:
    """The cameras are in the page, a strange name doesn't break it, and nothing is loaded from outside."""
    pose = np.eye(4)
    pose[:3, 3] = [2, -1, 0.5]
    values = {"camera_pose_matrix": pose, "img_width": 640, "img_height": 480, "distortion_type": 1}
    page = make_page({"cam_0": values, "</script>": values})

    content = re.search(r'<script type="application/json" id="cameras">(.*?)</script>', page).group(1)
    first, second = json.loads(content)
    assert (first["name"], second["name"]) == ("cam_0", "</script>")
    assert first["pose"] == pose.tolist()
    assert first["type"] == "640x480 fisheye"
    assert "{{" not in page
    assert not re.search(r"(src|href)=|https?://", page)
