"""
YAML Files
==========

Read and write YAML in the OpenCV format ("%YAML:1.0", "!!opencv-matrix").
A file is a plain dict in Python: matrices are numpy arrays, the rest is dict, list, int, float and str.
"""
from __future__ import annotations

# === Standard Libraries ===
import re
from pathlib import Path
from typing import Any

# === Third-Party Libraries ===
import cv2

# === Local ===
from mc_calib.errors import CalibrationError


__all__ = ["read_yaml", "write_yaml"]

# List of numbers after "key: " or "- ", it can take several lines: "data: [ 1., 0.5,\n 2. ]"
NUMBER_LIST = re.compile(r"^( *(?:[^\s\"]+:|-) )\[([^\]]*)\]", re.MULTILINE)

# Pose: 4x4 matrix, when its numbers are already in one line
POSE_MATRIX = re.compile(r"(rows: 4\n *cols: 4\n *dt: \w\n( *)data: )\[(.*)\]")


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
    storage = cv2.FileStorage(".yml", cv2.FILE_STORAGE_WRITE | cv2.FILE_STORAGE_MEMORY)
    for key, value in content.items():
        _write_value(storage, key, value)
    text = storage.releaseAndGetString()

    # OpenCV breaks long lists after 80 characters and has no option for it.
    # So make it readable here: poses as a 4x4 table, all other numbers in one line
    text = NUMBER_LIST.sub(_to_one_line, text)
    text = POSE_MATRIX.sub(_to_table, text)
    path.write_text(text, encoding="utf-8")


def _to_one_line(match: re.Match) -> str:
    """Convert "data: [ 1., 0.5,\\n 2. ]" to "data: [1.0, 0.5, 2.0]". The digits are not changed."""
    start, values = match.groups()
    numbers = [number.strip() for number in values.split(",")]
    return f"{start}[" + ", ".join(f"{number}0" if number.endswith(".") else number for number in numbers) + "]"


def _to_table(match: re.Match) -> str:
    """Write the 16 numbers of a pose as 4 rows with aligned columns."""
    start, indent, values = match.groups()
    # A space instead of "+", so the digits of positive and negative numbers are aligned
    numbers = [number if number.startswith("-") else f" {number}" for number in values.split(", ")]
    width = max(len(number) for number in numbers) + 3
    rows = ["".join(f"{number},".ljust(width) for number in numbers[i:i + 4]).rstrip() for i in range(0, 16, 4)]
    table = "\n".join(f"{indent}   {row}" for row in rows)
    return f"{start}[\n{table.rstrip(',')}]"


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
