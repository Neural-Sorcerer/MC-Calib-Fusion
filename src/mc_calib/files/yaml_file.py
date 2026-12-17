"""
YAML Files
==========

Read and write YAML in the OpenCV format ("%YAML:1.0", "!!opencv-matrix").
A file is a plain dict in Python: matrices are numpy arrays, the rest is dict, list, int, float and str.
"""
from __future__ import annotations

# === Standard Libraries ===
from pathlib import Path
from typing import Any

# === Third-Party Libraries ===
import cv2

# === Local ===
from mc_calib.errors import CalibrationError


__all__ = ["read_yaml", "write_yaml"]


def read_yaml(path: Path) -> dict[str, Any]:
    """
    Read an OpenCV YAML file.

    Args:
        path: Path to the file

    Returns:
        Content of the file

    Raises:
        CalibrationError: If the file doesn't exist or is not a valid YAML file
    """
    if not path.is_file():
        raise CalibrationError(f"File not found: {path}")

    try:
        storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
        content = _node_to_python(storage.root())
        storage.release()
    except cv2.error as error:
        raise CalibrationError(f"Could not read {path}: {error}") from error

    if not isinstance(content, dict):
        raise CalibrationError(f"Empty or broken YAML file: {path}")
    return content


def write_yaml(path: Path, content: dict[str, Any]) -> None:
    """
    Write an OpenCV YAML file.

    Args:
        path: Path to the file
        content: What to write
    """
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
    for key, value in content.items():
        _write_value(storage, key, value)
    storage.release()


def _node_to_python(node: cv2.FileNode) -> Any:
    """Convert a YAML node and everything inside it to Python objects."""
    if node.isMap():
        keys = node.keys()
        if {"rows", "cols", "dt", "data"} <= set(keys):
            return node.mat()
        return {key: _node_to_python(node.getNode(key)) for key in keys}
    if node.isSeq():
        return [_node_to_python(node.at(i)) for i in range(node.size())]
    if node.isInt():
        return int(node.real())
    if node.isReal():
        return node.real()
    if node.isString():
        return node.string()
    return None


def _write_value(storage: cv2.FileStorage, key: str, value: Any) -> None:
    """Write one value. Items of a list have an empty key."""
    if isinstance(value, dict):
        storage.startWriteStruct(key, cv2.FileNode_MAP)
        for child_key, child in value.items():
            _write_value(storage, child_key, child)
        storage.endWriteStruct()
    elif isinstance(value, list):
        # Numbers go in one line: [1, 2, 3]. Strings and nested lists go one per line
        is_flat = all(isinstance(item, (int, float)) for item in value)
        storage.startWriteStruct(key, cv2.FileNode_SEQ | (cv2.FileNode_FLOW if is_flat else 0))
        for item in value:
            _write_value(storage, "", item)
        storage.endWriteStruct()
    else:
        storage.write(key, value)  # int, float, str or numpy matrix
