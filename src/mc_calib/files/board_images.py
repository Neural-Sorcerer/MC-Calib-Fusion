"""
Board Images
============

Generates the images of the ChArUco boards for printing.
"""
from __future__ import annotations

# === Standard Libraries ===
import logging
from pathlib import Path

# === Third-Party Libraries ===
import cv2

# === Local ===
from mc_calib.config import BoardsConfig
from mc_calib.errors import CalibrationError
from mc_calib.files.yaml_file import read_yaml
from mc_calib.models.board import create_charuco_boards


__all__ = ["save_board_images"]

log = logging.getLogger(__name__)

INNER_MARGIN = 10   # pixels around the squares, inside the resolution of the board
WHITE = 255


def save_board_images(config_path: Path, output_dir: Path) -> None:
    """
    Save one PNG per board.

    Args:
        config_path: Config with the layout of the boards, see `configs/backup/charuco_generate.yml`
        output_dir: Folder for the images
    """
    raw = read_yaml(config_path)
    boards = create_charuco_boards(BoardsConfig.from_dict(raw))
    widths = raw.get("resolution_x_per_board") or [raw.get("resolution_x")] * len(boards)
    heights = raw.get("resolution_y_per_board") or [raw.get("resolution_y")] * len(boards)
    if None in widths or None in heights:
        raise CalibrationError("\"resolution_x\" and \"resolution_y\" are required to generate the boards")

    margin_ratio = raw.get("margin_ratio", 0.05)
    margin_color = [raw.get(f"margin_color_{channel}", WHITE) for channel in "bgr"]

    output_dir.mkdir(parents=True, exist_ok=True)
    for i, (board, width, height) in enumerate(zip(boards, widths, heights)):
        image = cv2.cvtColor(board.generateImage((width, height), marginSize=INNER_MARGIN), cv2.COLOR_GRAY2BGR)
        margin_x, margin_y = int(width * margin_ratio), int(height * margin_ratio)
        image = cv2.copyMakeBorder(
            image, margin_y, margin_y, margin_x, margin_x, cv2.BORDER_CONSTANT, value=margin_color
        )
        path = output_dir / f"charuco_board_{i:03d}.png"
        cv2.imwrite(str(path), image)
        log.info("Saved %s (%dx%d)", path, image.shape[1], image.shape[0])
