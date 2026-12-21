"""
Calibration Charts
==================

Draws the measurements of `calibration_metrics.py`, that script calls `save_charts`.

All distances have the unit of `square_size` in the config of the calibration.
"""
from __future__ import annotations

# === Standard Libraries ===
from pathlib import Path
from typing import TYPE_CHECKING

# === Third-Party Libraries ===
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

# === Local ===
if TYPE_CHECKING:
    from calibration_metrics import Measurements


__all__ = ["save_charts"]

BLUE, ORANGE, GRAY, TEXT = "#257de0", "#f47230", "#e4e4e4", "#191919"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#9dc8f7", "#257de0", "#0e3d7e"])

COLUMNS = 4            # charts in a row, if there is one chart per camera
RADIUS_BINS = 10       # rings from the center of the image to its corner
MIN_RING_CORNERS = 20  # the mean error of fewer corners is random


def save_charts(measured: Measurements, folder: Path) -> None:
    """Save all charts of one calibration as PNG."""
    folder.mkdir(parents=True, exist_ok=True)
    charts = {
        "01_reprojection": draw_reprojection(measured),
        "02_accuracy_3d": draw_accuracy_3d(measured),
        "03_coverage": draw_coverage(measured),
        "04_common_boards": draw_common_boards(measured),
        "05_frames": draw_frames(measured),
        "06_distortion": draw_distortion(measured),
    }
    for name, figure in charts.items():
        figure.savefig(folder / f"{name}.png", dpi=110)


def draw_reprojection(measured: Measurements) -> Figure:
    """Draw the reprojection errors of the calibration: all corners together, and each camera."""
    figure = Figure(figsize=(16, 4.5), layout="constrained")
    histogram, cumulative, boxes = figure.subplots(1, 3)
    errors = np.concatenate(list(measured.reprojection.values()))
    limit = np.percentile(errors, 99)

    draw_histogram(histogram, errors, (0, limit))
    for percent, color, name in ((50, TEXT, "median"), (95, ORANGE, "95 % are below")):
        value = np.percentile(errors, percent)
        histogram.axvline(value, color=color, label=f"{name}: {value:.2f} px")
    histogram.legend()
    set_texts(histogram, "Reprojection error of all corners", "error, px (the biggest 1 % is not shown)", "corners")

    cumulative.plot(np.sort(errors), np.linspace(0, 100, len(errors)), color=BLUE, linewidth=2)
    cumulative.set_xlim(0, limit)
    set_texts(cumulative, "How many corners are better than X", "error, px", "corners, %")

    names = [camera.name for camera in measured.rig.cameras]
    per_camera = {name: [np.empty(0)] for name in names}
    for (_, name), values in measured.reprojection.items():
        per_camera[name].append(values)
    boxes.boxplot(
        [np.concatenate(values) for values in per_camera.values()],
        showfliers=False,
        medianprops={'color': ORANGE, 'linewidth': 2},
    )
    set_names(boxes, names, start=1)
    set_texts(boxes, "Each camera (box: the middle 50 % of corners)", "", "error, px")
    return figure


def draw_accuracy_3d(measured: Measurements) -> Figure:
    """Draw the errors of the triangulated points."""
    figure = Figure(figsize=(16, 4.5), layout="constrained")
    histogram, by_distance, by_camera = figure.subplots(1, 3)
    errors, distances = measured.side_errors, measured.side_distances

    if len(errors):
        limit = np.percentile(np.abs(errors), 99)
        draw_histogram(histogram, errors, (-limit, limit))
        histogram.axvline(np.mean(errors), color=ORANGE, label=f"mean: {np.mean(errors):+.3g}")
        histogram.legend()

        # --- Each group has the same number of sides, so all bars are equally reliable ---
        groups = np.array_split(np.argsort(distances), 5)
        draw_median_and_95(by_distance, [np.abs(errors[group]) for group in groups])
        set_names(by_distance, [f"{distances[g].min():.4g}–\n{distances[g].max():.4g}" for g in groups if len(g)])
    set_texts(histogram, "Error of a square side", "measured minus real length (the biggest 1 % is not shown)", "sides")
    set_texts(by_distance, "Same error, by distance", "distance to the closest camera", "error of a square side")

    names = list(measured.other_cameras)
    values = [distance for _, distance in measured.other_cameras.values()]
    draw_median_and_95(by_camera, values)
    set_names(by_camera, [f"{name}\n({len(value)})" for name, value in zip(names, values)])
    set_texts(by_camera, "Does the camera agree with the others?", "camera (number of checked corners)", "3D distance")
    return figure


def draw_coverage(measured: Measurements) -> Figure:
    """Draw where the corners are in the images."""
    figure, axes = camera_grid(measured, row_height=3.4)
    corners = measured.corners
    for camera_id, (camera, ax) in enumerate(zip(measured.rig.cameras, axes)):
        pixels = corners.pixels[corners.camera_ids == camera_id]
        width, height = camera.image_size
        ax.scatter(pixels[:, 0], pixels[:, 1], s=5, alpha=0.5, color=BLUE, linewidths=0)
        ax.set(xlim=(0, width), ylim=(height, 0), aspect="equal")
        ax.set_title(f"{camera.name}: {len(pixels)} corners", color=TEXT)
    figure.suptitle("Detected corners. The distortion is not reliable at the empty places")
    return figure


def draw_common_boards(measured: Measurements) -> Figure:
    """Draw how many boards each pair of cameras sees at the same time."""
    corners, names = measured.corners, [camera.name for camera in measured.rig.cameras]
    views, view_of_point = np.unique(corners.points[:, :2], axis=0, return_inverse=True)
    is_seen = np.zeros((len(views), len(names)), dtype=int)
    is_seen[view_of_point.ravel()[corners.point_ids], corners.camera_ids] = 1
    common = is_seen.T @ is_seen

    size = 3 + 0.6 * len(names)
    figure = Figure(figsize=(size, size), layout="constrained")
    ax = figure.subplots()
    ax.imshow(common, cmap=BLUES, vmin=0)
    for (row, column), number in np.ndenumerate(common):
        ax.text(column, row, number, ha="center", va="center", color="white" if number > common.max() / 2 else TEXT)
    ax.set_xticks(range(len(names)), names, rotation=45)
    ax.set_yticks(range(len(names)), names)
    ax.set_title("Boards seen by both cameras\n(0: only other cameras link this pair)", color=TEXT)
    return figure


def draw_frames(measured: Measurements) -> Figure:
    """Draw the reprojection error of each frame, to find bad images."""
    figure = Figure(figsize=(16, 4.5), layout="constrained")
    ax = figure.subplots()
    frames = sorted({frame_id for frame_id, _ in measured.reprojection})
    means = np.array([
        np.mean(np.concatenate([errors for (frame, _), errors in measured.reprojection.items() if frame == frame_id]))
        for frame_id in frames
    ])
    ax.bar(frames, means, color=BLUE)
    ax.margins(x=0.01)
    for index in np.argsort(means)[-5:]:
        ax.annotate(frames[index], (frames[index], means[index]), ha="center", va="bottom", color=TEXT)
    set_texts(ax, "Reprojection error of each frame (numbers: the 5 worst frames)", "frame", "mean error, px")
    return figure


def draw_distortion(measured: Measurements) -> Figure:
    """Draw how the error of each camera alone changes from the center of the image to its corners."""
    figure, axes = camera_grid(measured, row_height=3, sharey=True)
    corners = measured.corners
    edges = np.linspace(0, 1, RADIUS_BINS + 1)
    for camera_id, (camera, ax) in enumerate(zip(measured.rig.cameras, axes)):
        mask = (corners.camera_ids == camera_id) & np.isfinite(measured.single_camera_errors)
        half_size = np.array(camera.image_size) / 2
        radius = np.linalg.norm(corners.pixels[mask] - half_size, axis=1) / np.linalg.norm(half_size)
        ring = np.digitize(radius, edges) - 1
        errors = [measured.single_camera_errors[mask][ring == index] for index in range(RADIUS_BINS)]
        means = [np.mean(values) if len(values) >= MIN_RING_CORNERS else np.nan for values in errors]
        ax.plot((edges[:-1] + edges[1:]) / 2, means, color=BLUE, linewidth=2, marker="o")
        ax.set_xlim(0, 1)
        set_texts(ax, camera.name, "0: image center, 1: corner", "mean error, px")
    axes[0].set_ylim(bottom=0)  # for all cameras, after the last line is drawn
    figure.suptitle("Each camera alone. If the error grows to the right, the distortion can be wrong there")
    return figure


# --- Small helpers ---

def camera_grid(measured: Measurements, row_height: float, sharey: bool = False) -> tuple[Figure, list[Axes]]:
    """Make a figure with one chart per camera."""
    nb_cameras = len(measured.rig.cameras)
    nb_rows = int(np.ceil(nb_cameras / COLUMNS))
    figure = Figure(figsize=(16, 0.6 + row_height * nb_rows), layout="constrained")
    axes = list(figure.subplots(nb_rows, COLUMNS, sharey=sharey, squeeze=False).ravel())
    for ax in axes[nb_cameras:]:
        ax.remove()
    return figure, axes[:nb_cameras]


def draw_histogram(ax: Axes, values: np.ndarray, limits: tuple[float, float]) -> None:
    """Draw how many values there are of each size."""
    ax.hist(values, bins=80, range=limits, color=BLUE)


def draw_median_and_95(ax: Axes, groups: list[np.ndarray]) -> None:
    """Draw two bars for each group: the median, and the value that is bigger than 95 % of the group."""
    for shift, color, name, percent in ((-0.2, BLUE, "median", 50), (0.2, ORANGE, "95 % are below", 95)):
        heights = [np.percentile(group, percent) if len(group) else np.nan for group in groups]
        ax.bar(np.arange(len(groups)) + shift, heights, width=0.37, color=color, label=name)
    ax.legend()


def set_names(ax: Axes, names: list[str], start: int = 0) -> None:
    """Write names under the bars, rotated if they are long."""
    is_long = max(len(line) for name in names for line in name.split("\n")) * len(names) > 70
    ax.set_xticks(range(start, start + len(names)), names, rotation=30 if is_long else 0)


def set_texts(ax: Axes, title: str, x_label: str, y_label: str) -> None:
    """Set the title and labels, and draw thin lines behind the chart."""
    ax.set_title(title, color=TEXT)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(axis="y", color=GRAY)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
