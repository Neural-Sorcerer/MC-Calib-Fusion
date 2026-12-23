# 📚 About MC-Calib-Fusion

**MC-Calib-Fusion** finds the intrinsics and the relative poses of several cameras from images of ChArUco boards.
The cameras can be perspective or fisheye, and they don't have to see the same board at the same time.

It is a pure Python version of [MC-Calib](https://github.com/rameau-fr/MC-Calib) by Rameau et al. ([paper](docs/MC-Calib.pdf)), released under the [MIT License](LICENSE).
The C++ version is in the [`legacy`](https://github.com/Neural-Sorcerer/MC-Calib-Fusion/tree/legacy) branch.

![MC-Calib](docs/illustration.png)

## Quick Start

You need [conda](https://docs.conda.io/en/latest/miniconda.html). The default installation `[all]` has everything: the calibration, the scripts that check the results and the tests.
For a smaller environment choose only what it needs:

| Install                        | What you get                                                                       |
| ------------------------------ | ---------------------------------------------------------------------------------- |
| `pip install -e ".[all]"`      | Everything (default)                                                               |
| `pip install -e .`             | Only the calibration: `numpy` and `opencv`                                         |
| `pip install -e ".[analysis]"` | The calibration and the scripts in `python_utils` (`matplotlib`, `pyyaml`, `tqdm`) |
| `pip install -e ".[dev]"`      | The calibration and the tests (`pytest`)                                           |

```bash
# 1. Install
conda create -n mc-calib python=3.12
conda activate mc-calib
pip install -e ".[all]"

# 2. Calibrate. The results are saved to `save_path` of the config
mc-calib calibrate configs/my_config.yml

# 3. Check the accuracy: tables and charts
python python_utils/calibration_metrics.py -d data/my_dataset/results

# --- Optional: TVs, wall markers and health check of the cameras ---
# 4. Create the images to show full screen on the TVs
python -m mc_calib.scene create-patterns configs/2026_12_01_lab_tvs_markers.yml -o tv_patterns

# 5. Find the poses of the TVs and wall markers. The images are read from `root_path` of the config
python -m mc_calib.scene map configs/2026_12_01_lab_tvs_markers.yml

# 6. Any time later: check on 1-3 new images per camera that no camera moved
python -m mc_calib.scene check configs/2026_12_01_lab_tvs_markers.yml /path/to/new_capture

# --- See the result ---
# 7. Look at the cameras in 3D in the browser, with the TVs and wall markers if step 5 was done
python python_utils/show_cameras.py -d data/my_dataset/results
```

Steps 2, 3 and 7 are explained in [Calibration Steps](#calibration-steps), steps 4-6 in [TVs, Wall Markers and Health Check](#tvs-wall-markers-and-health-check-optional).

## How It Works

```text
                        Images of all cameras
                                  ▼
┌───────────────────────────────────────────────────────────────────┐
│ 1. Detect boards                                                  │
│ find the ChArUco corners in each image                            │
└─────────────────────────────────┬─────────────────────────────────┘
                                  ▼
┌───────────────────────────────────────────────────────────────────┐
│ 2. Calibrate intrinsics                                           │
│ each camera alone: focal length, center, distortion               │
└─────────────────────────────────┬─────────────────────────────────┘
                                  ▼
┌───────────────────────────────────────────────────────────────────┐
│ 3. Build 3D objects                                               │
│ boards seen together in one image = one rigid object              │
└─────────────────────────────────┬─────────────────────────────────┘
                                  ▼
┌───────────────────────────────────────────────────────────────────┐
│ 4. Build camera groups                                            │
│ cameras that see the same object = one group                      │
└─────────────────────────────────┬─────────────────────────────────┘
                                  ▼
┌───────────────────────────────────────────────────────────────────┐
│ 5. Join groups                                                    │
│ cameras without common view are linked by their motion (hand-eye) │
└─────────────────────────────────┬─────────────────────────────────┘
                                  ▼
┌───────────────────────────────────────────────────────────────────┐
│ 6. Refine groups                                                  │
│ improve everything together until the projection error is minimal │
└─────────────────────────────────┬─────────────────────────────────┘
                                  ▼
                         Results: *.yml files
```

Two ideas are used in almost every step:

- **Link.** If A and B are seen together, we know the pose between them. If B and C are also seen together, we know A-C too.
  It works in the same way for boards (step 3), cameras (step 4) and groups (step 5).
- **Refine.** Project the 3D corners to the images with the current calibration, and move all poses until the projected corners are as close as possible to the detected ones.

### Where to find it in the code

Start with [`pipeline.py`](src/mc_calib/pipeline.py), it runs the steps one by one.

```text
src/mc_calib/
├── main.py         command line
├── config.py       reads configs/*.yml
├── console.py      colors and layout of the log
├── pipeline.py     <- start here: runs the 6 steps and saves the results
├── steps/          one file per step of the diagram
├── models/         what we calibrate: board, camera, 3D object, camera group
├── geometry/       math: poses, projection, PnP, hand-eye, bundle adjustment
└── files/          reading and writing of images and yml files

python_utils/       scripts to check the results
```

Names of the poses say what they do: `camera_from_board` moves a point from the board to the camera, so `camera_from_board = camera_from_object @ object_from_board`.

## Calibration Steps

1. **Generate and print the boards**

   ```bash
   mc-calib create-boards configs/backup/charuco_generate.yml
   ```

   The images are saved to `charuco_boards/`. A printed board must be perfectly flat, without bends and waves.

2. **Collect the images**

   - All cameras must take the images at the **exact same time**.
   - Use **global shutter** cameras if possible, and avoid motion blur.
   - Cameras without common view need at least 4 common frames, with different rotations of the boards.

   ```text
   data/my_dataset/
   ├── images/                 root_path in the config
   │   ├── cam_0/              folder name = camera name
   │   │   ├── 00000.png       same name in all cameras = same time
   │   │   └── 00001.png
   │   └── DMS_sr00123/
   │       ├── 00000.png
   │       └── 00001.png
   └── results/                save_path in the config, created by the calibration
   ```

   - **Folders**: list them in `camera_names`. Use only latin letters, digits, `_` and `-`, and start with a letter or `_`. The first camera is the origin of all poses.
   - **Images**: `jpg`, `jpeg`, `png`, `bmp`, `jp2`, `tif`, `tiff`. Other files and subfolders are ignored. If a camera has no image for a frame, only this camera is skipped in this frame.

3. **Write a config**

   Copy a config from `configs/` to `configs/my_config.yml` and edit it, each parameter is explained there.
   Relative paths are relative to **the folder of the config**. Measure `square_size` on the printed board: if it is wrong, all distances are wrong, and no check below can see it.

4. **Run the calibration**

   ```bash
   mc-calib calibrate configs/my_config.yml
   ```

5. **Check the log and the images**

   The calibration ends with a table of the reprojection error: the distance in pixels between the detected corners and the corners projected with the found cameras.

   ```text
            images  mean, px  median     min     max    95 %        fx        fy        cx        cy
     cam_0      50    0.4509   0.397   0.002   3.257   1.162    998.95    999.09   1279.10    880.44
     cam_1      25    0.6321   0.539   0.012   4.020   1.324    998.51    998.40   1269.52    874.46
     ...
     Mean reprojection error: 0.4770 px
   ```

   The mean is the main number. One camera with a much bigger error than the others has a problem.
   In the images in `Reprojection/` the red (projected) dots must be hidden under the green (detected) dots.

6. **Measure the accuracy in 3D**

   A small error in pixels doesn't prove that the cameras are in the right place. This script finds the corners in 3D and compares them with the real board:

   ```bash
   python python_utils/calibration_metrics.py -d data/my_dataset/results
   ```

   | Look at                                   | Good result                                                                      |
   | ----------------------------------------- | -------------------------------------------------------------------------------- |
   | `Square side error`, `Board corner error` | Small enough for your task. The unit is the unit of `square_size`                |
   | `Scale error`                             | Close to 0 %                                                                     |
   | `Other cameras check`                     | Similar for all cameras. A camera with a big value doesn't agree with the others |
   | `Charts/03_coverage.png`                  | Corners everywhere in the image, no big empty places                             |
   | `Charts/04_common_boards.png`             | Each camera has many common boards with other cameras                            |
   | `Charts/05_frames.png`                    | No frames that are much worse than the others                                    |

   All numbers and charts are explained in [`python_utils/README.md`](python_utils/README.md).

7. **Look at the cameras in 3D**

   ```bash
   python python_utils/show_cameras.py -d data/my_dataset/results
   ```

   The page opens in the browser. Check that the cameras are where they really are and look in the right direction.
   Click a camera to see the distances to the others, and compare one or two of them with a tape measure. This is the only check that can find a wrong `square_size`.

8. **Compare several calibrations** (optional)

   A calibration looks better on its own images, so compare them on a new recording that none of them used:

   ```bash
   # Detect the corners of the new recording: root_path and save_path of this config are its folders
   mc-calib calibrate configs/new_recording.yml

   # Measure both calibrations on these corners
   python python_utils/calibration_metrics.py -d results_1 results_2 \
       --keypoints data/new_recording/results/Details/detected_keypoints_data.yml
   ```

   The better calibration has the smaller `Square side error`, `Board corner error` and `Other cameras check`. Don't compare `Reprojection error` here: it always comes from the own images of each calibration.

If the result is bad, the most common reasons are: a board that is not flat, boards that moved relative to each other, blurred images, cameras that are not synchronized, and too few images where two cameras see the same board.
Remove the bad frames or record more images, and calibrate again.

## Results

All files are saved to `save_path`. Usually you need only the first one, `Details/` has the supporting files:

| File                                       | What is inside                                                                                                                                                                                                        |
| ------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `calibrated_cameras_data.yml`              | **Main result.** For each camera: `camera_matrix`, `distortion_vector`, `distortion_type` (0: perspective, 1: fisheye), image size and `camera_pose_matrix` (4x4, moves a point from this camera to the first camera) |
| `Details/calibrated_objects_data.yml`      | 3D corners of each object. 5xN matrix, rows: x, y, z, board id, corner id                                                                                                                                             |
| `Details/calibrated_objects_pose_data.yml` | Pose of the object in each camera and frame. 6xN matrix, rows: rotation vector (3), translation (3)                                                                                                                   |
| `Details/calibrated_boards_poses_data.yml` | Pose of each detected board in its camera. One line per board: camera, board, frame, 3x3 rotation, translation                                                                                                        |
| `Details/reprojection_error_data.yml`      | Reprojection error of each corner, by frame and camera                                                                                                                                                                |
| `Details/detected_keypoints_data.yml`      | Detected corners. Write its path to `keypoints_path` to skip the detection next time                                                                                                                                  |
| `Detection/`, `Reprojection/`              | Images with the detected and projected corners                                                                                                                                                                        |
| `Details/metrics.json`, `Charts/*.png`     | Saved by `calibration_metrics.py`                                                                                                                                                                                     |
| `Charts/cameras_3d.html`                   | Saved by `show_cameras.py`, open it in any browser                                                                                                                                                                    |

The unit of all distances is the unit of `square_size` in the config.

## TVs, Wall Markers and Health Check (optional)

`mc_calib.scene` is a separate tool for a calibrated rig: it is not used by the calibration and needs no extra packages.
Its config describes what the TVs show and which markers are on the walls: [configs/2026_12_01_lab_tvs_markers.yml](configs/2026_12_01_lab_tvs_markers.yml),
and where the images are (`root_path`) and where the results go (`save_path`).
A capture is the same as for the calibration: one folder per camera (`cam_0/00000.png`, ...), a few images of a still scene.

```bash
# 1. Images to show full screen on the TVs (ChArUco and checkerboard are the same as checker.py). The names have the specs:
#    squares, dictionary and board, for example tv_1_charuco_16x9_5X5_1000_board3.png
python -m mc_calib.scene create-patterns configs/2026_12_01_lab_tvs_markers.yml -o tv_patterns

# 2. After the calibration: capture the TVs with their boards and the wall markers to root_path, find their poses
python -m mc_calib.scene map configs/2026_12_01_lab_tvs_markers.yml

# 3. Any time later: capture 1-3 images per camera, check that no camera moved
python -m mc_calib.scene check configs/2026_12_01_lab_tvs_markers.yml /path/to/new_capture
```

| Pattern on the TVs (`tv_pattern`) | Which TV is it                                         | Partly visible board |
| --------------------------------- | ------------------------------------------------------ | -------------------- |
| `charuco`                         | Each TV shows its own board (`board` in the config)    | Yes                  |
| `apriltag`                        | Each TV shows its own tag ids                          | Yes                  |
| `checkerboard`                    | From the board size and the x of the TV (`tv_x_order`) | No, the whole board  |

`map` writes two files to `save_path` (or to `-o`). The cameras are copied unchanged:

| File                                           | What is inside                                                                                                                                                                                                  |
| ---------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `calibrated_cameras_data_with_TVs.yml`         | Cameras + `tv_N`: screen size in px and mm, `square_size_mm`, `num_square_width/height` and `camera_pose_matrix` (TV to first camera; origin: top-left corner of the screen, x right, y down, z into the screen) |
| `calibrated_cameras_data_with_TVs_markers.yml` | The same + `marker_<dictionary>_<id>`: dictionary, id, `size_mm` and `camera_pose_matrix` (origin: center of the marker, z into the wall)                                                                       |
| `Details/detected_TVs_markers_data.yml`        | Where each camera saw the points of the TVs and markers, `check` compares the new images with it                                                                                                                 |
| `TVs_markers/<camera>/`                        | Images of the capture: detected points (green), all points projected from the pose (red), outline (cyan: not detected here), axes, error                                                                           |
| `TVs_markers/z_debug/<camera>.jpg`             | The first of these images of every camera in one folder, to look through them fast                                                                                                                              |

A camera that disagrees with the others on a target (more than 5 px) is left out of its pose and reported.
`check` compares each camera with the map: the shift is given in mm on a point at `at_distance_mm`, the worst
place (a TV, a sheet of markers) counts. A TV or marker that moved is reported and not held against the cameras.

| Column of `check`      | Compares the detected points with                                              | On the images of `map`                  |
| ---------------------- | ------------------------------------------------------------------------------ | --------------------------------------- |
| `shift mm`, `shift px` | the points detected in the images of `map` (`worst place`). Gives the status   | 0                                       |
| `error mm`, `error px` | the points projected with the calibration. Gives the status if the shift is `-` | a few mm: the errors of the calibration |

The images of the last check are in `TVs_markers_health_check/` of `save_path` (same folders as `TVs_markers/`): if a camera moved, all
its red points (where the map says) are shifted the same way from the green ones (detected). Each check replaces them.
The frame around an image is the status of its camera: green OK, orange WARN, red FAIL, gray not checked.
Exit code: 0 all OK, 1 a warning or a camera that sees no target, 2 a camera failed, 3 could not run.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests with rendered images are skipped until you put the folder `Blender_Images` from the [synthetic data](https://drive.google.com/file/d/1CxaXUbO4E9WmaVrYy5aMeRLKmrFB_ARl/view?usp=sharing) to `data/`.
There is also [real data](https://drive.google.com/file/d/143jdSi5fxUGj1iEGbTIQPfSqcOyuW-MR/view?usp=sharing) from the authors of the paper.

## Citation

If you use this project in your research, please cite:

```text
@article{RAMEAU2022103353,
title = {MC-Calib: A generic and robust calibration toolbox for multi-camera systems},
journal = {Computer Vision and Image Understanding},
pages = {103353},
year = {2022},
issn = {1077-3142},
doi = {https://doi.org/10.1016/j.cviu.2021.103353},
url = {https://www.sciencedirect.com/science/article/pii/S1077314221001818},
author = {Francois Rameau and Jinsun Park and Oleksandr Bailo and In So Kweon},
keywords = {Camera calibration, Multi-camera system},
}
```
