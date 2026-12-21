"""
YAML File Tests
===============
"""
from __future__ import annotations

# === Standard Libraries ===
from pathlib import Path

# === Third-Party Libraries ===
import numpy as np

# === Local ===
from mc_calib.files.yaml_file import read_yaml, write_yaml


def test_numbers_are_readable_and_exact(tmp_path: Path) -> None:
    """A pose is a 4x4 table, other numbers take one line, and all values are the same after reading."""
    rng = np.random.default_rng(0)
    content = {
        "pose": np.vstack([rng.normal(scale=1000, size=(3, 4)), [0, 0, 0, 1]]),
        "small": np.array([[1e-5, -9.336496816139794e-06, 1e20]]),
        "float32": rng.normal(size=(5000, 1)).astype(np.float32),
        "ids": np.arange(100, dtype=np.int32)[:, None],
        "points": [rng.normal(size=200).tolist(), [1.0, 2.5]],
        "empty": [],
        "paths": ["/data/a [1., 2. ], b/1.png", "/data/cam: [ 3. ]/2.png"],
    }
    path = tmp_path / "test.yml"
    write_yaml(path, content)
    loaded = read_yaml(path)

    # --- Format: only the first 3 rows of the pose continue on the next line ---
    lines = path.read_text(encoding="utf-8").splitlines()
    start = lines.index("   data: [")
    assert [len(line.rstrip("]").rstrip(",").split(",")) for line in lines[start + 1:start + 5]] == [4, 4, 4, 4]
    assert [i for i, line in enumerate(lines) if line.endswith(",")] == [start + 1, start + 2, start + 3]

    # --- Values ---
    for key in ("pose", "small", "float32", "ids"):
        assert loaded[key].dtype == content[key].dtype
        np.testing.assert_array_equal(loaded[key], content[key])
    for key in ("points", "empty", "paths"):
        assert loaded[key] == content[key]
