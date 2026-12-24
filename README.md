# 📚 About MC-Calib-Fusion

**MC-Calib-Fusion** finds the intrinsics and the relative poses of several cameras from images of ChArUco boards.
The cameras can be perspective or fisheye, and they don't have to see the same board at the same time.

It is a pure Python version of [MC-Calib](https://github.com/rameau-fr/MC-Calib) by Rameau et al. ([paper](docs/MC-Calib.pdf)), released under the [MIT License](LICENSE).
The C++ version is in the [`legacy`](https://github.com/Neural-Sorcerer/MC-Calib-Fusion/tree/legacy) branch.

![MC-Calib](docs/illustration.png)

## Quick Start

You need [conda](https://docs.conda.io/en/latest/miniconda.html).

```bash
# 1. Install
conda create -n mc-calib python=3.12
conda activate mc-calib
pip install -e ".[all]"

# 2. Collect the images of the boards. This script is only for the GT-LAB rig, for another rig prepare your own
./data_collection/gt_lab/run_collection.sh out=data/my_dataset/images

# 3. Calibrate. The results are saved to `save_path` of the config
mc-calib calibrate configs/my_config.yml

# 4. Check the accuracy: tables and charts
python python_utils/calibration_metrics.py -d data/my_dataset/results

# --- Optional: TVs, wall markers and health check of the cameras ---
# 5. Create the images and show them full screen on the TVs. The second script is only for the GT-LAB, as step 2
python -m mc_calib.scene create-patterns configs/2026_12_01_lab_tvs_markers.yml -o tv_patterns
./data_collection/gt_lab/show_on_tvs.py show

# 6. Collect the images of the TVs and wall markers, nothing moves. Only for the GT-LAB rig, as step 2
./data_collection/gt_lab/run_collection.sh out=data/my_dataset/images_tvs_markers

# 7. Find the poses of the TVs and wall markers. The images are read from `images_path` of the config
python -m mc_calib.scene map configs/2026_12_01_lab_tvs_markers.yml

# 8. Any time later: check on 1-3 new images per camera that no camera moved
python -m mc_calib.scene check configs/2026_12_01_lab_tvs_markers.yml /path/to/new_capture

# --- See the result ---
# 9. Look at the cameras in 3D in the browser, with the TVs and wall markers if step 7 was done
python python_utils/show_cameras.py -d data/my_dataset/results
```

Steps 2-4 are explained in [Calibration Steps](#calibration-steps), steps 5-8 in [TVs, Wall Markers and Health Check](#tvs-wall-markers-and-health-check-optional), step 9 in [Look at the Cameras in 3D](#look-at-the-cameras-in-3d).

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
├── main.py         # command line
├── config.py       # reads configs/*.yml
├── console.py      # colors and layout of the log
├── pipeline.py     # <- start here: runs the 6 steps and saves the results
├── steps/          # one file per step of the diagram
├── models/         # what we calibrate: board, camera, 3D object, camera group
├── geometry/       # math: poses, projection, PnP, hand-eye, bundle adjustment
└── files/          # reading and writing of images and yml files

data_collection/    # scripts that capture the images, only for the GT-LAB rig
python_utils/       # scripts to check the results
```

Names of the poses say what they do: `camera_from_board` moves a point from the board to the camera, so `camera_from_board = camera_from_object @ object_from_board`.

## Calibration Steps

1. **Make the boards**

   Generate them with the [calib.io pattern generator](https://calib.io/pages/camera-calibration-pattern-generator), one PDF per board, and give the PDFs to a manufacturer with the material you prefer.
   For two boards of 7x7 squares, 100 mm each:

   | Setting              | Board 0      | Board 1      |
   | -------------------- | ------------ | ------------ |
   | Target Type          | ChArUco      | ChArUco      |
   | Board Width / Height | 800 / 800 mm | 800 / 800 mm |
   | Dictionary           | DICT_6X6     | DICT_6X6     |
   | ChArUco Legacy       | off          | off          |
   | Start ID             | **0**        | **24**       |
   | Rows / Columns       | 7 / 7        | 7 / 7        |
   | Checker Width        | 100 mm       | 100 mm       |

   - **More boards**: Start ID of the next board = Start ID of this board + `rows * columns / 2`, rounded down. For five 7x7 boards: 0, 24, 48, 72, 96.
   - **Other size**: use a Checker Width divisible by 4 mm, so that the marker is exactly 75% of the square, as in the configs.
   - **Manufacturer**: ask for a stiff and matte material, and a perfectly flat board, without bends and waves. The PDF must be printed at 100% scale ("Fit to Page" off) and without rasterisation.
     Send the sizes too, so that they can check the result: board 800 x 800 mm, pattern 700 x 700 mm, square 100 mm, marker 75 mm, white margin 50 mm.
   - **Finished board**: measure a square and write its real size to `square_size` of the config.
   - **Something more complex**, for example a target visible from several sides: fix several boards together as one rigid rig. Each board needs its own Start ID. Don't measure how they are placed, the calibration finds it from images where two or more boards are visible together.

2. **Collect the images**

   - All cameras must take the images at the **exact same time**.
   - Use **global shutter** cameras if possible, and avoid motion blur.
   - Cameras without common view need at least 4 common frames, with different rotations of the boards.

   ```text
   data/my_dataset/
   ├── images/                 # images_path in the config
   │   ├── cam_0/              # folder name = camera name
   │   │   ├── 00000.png       # same name in all cameras = same time
   │   │   └── 00001.png
   │   └── DMS_sr00123/
   │       ├── 00000.png
   │       └── 00001.png
   └── results/                # save_path in the config, created by the calibration
   ```

   - **Folders**: list them in `camera_names`. Use only latin letters, digits, `_` and `-`, and start with a letter or `_`. The first camera is the origin of all poses.
   - **Images**: `jpg`, `jpeg`, `png`, `bmp`, `jp2`, `tif`, `tiff`. Other files and subfolders are ignored. If a camera has no image for a frame, only this camera is skipped in this frame.

   In the GT-LAB this script does it: it checks that all cameras are synchronized, shows them live and saves one shot of every camera on `Space`.

   ```bash
   ./data_collection/gt_lab/run_collection.sh out=data/my_dataset/images
   ```

   It works only with the hardware of the GT-LAB. For another rig prepare your own script or modify this one, only the folders above matter.
   Everything about it is in [`data_collection/gt_lab/README.md`](data_collection/gt_lab/README.md).

3. **Write a config**

   Copy a config from `configs/` to `configs/my_config.yml` and edit it, each parameter is explained there.
   Relative paths are relative to **the folder of the config**. Measure `square_size` on the printed board: if it is wrong, all distances are wrong, and no check below can see it.

   With `cam_params_path: "None"` the intrinsics are found from the same images. You can also calibrate each camera alone first, with my other repository [Intrinsics-Studio](https://github.com/Neural-Sorcerer/Intrinsics-Studio):
   it has a GUI, supports perspective and fisheye cameras, and helps to collect good images. Then collect all its `calibration.xml` to one file for `cam_params_path`.
   Write first in [`intrinsics.yml`](data_collection/gt_lab/intrinsics.yml) which serial is which camera:

   ```bash
   python python_utils/make_initial_intrinsics.py data_collection/gt_lab/intrinsics.yml \
       -o data/my_dataset/initial_params/calibrated_cameras_data_initial.yml
   ```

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

7. **Compare several calibrations** (optional)

   A calibration looks better on its own images, so compare them on a new recording that none of them used:

   ```bash
   # Detect the corners of the new recording: images_path and save_path of this config are its folders
   mc-calib calibrate configs/new_recording.yml

   # Measure both calibrations on these corners
   python python_utils/calibration_metrics.py -d results_1 results_2 \
       --keypoints data/new_recording/results/Details/detected_keypoints_data.yml
   ```

   The better calibration has the smaller `Square side error`, `Board corner error` and `Other cameras check`. Don't compare `Reprojection error` here: it always comes from the own images of each calibration.

8. **Check on new images with another board** (optional)

   How good is the calibration on images that it has never seen? The cameras are taken from `calibrated_cameras_data.yml` and are not changed:

   ```bash
   python python_utils/validate_calibration.py configs/2026_12_01_lab_validation.yml
   ```

   The config has the format of the calibration configs: the new board, the new images, and the calibration to check in `cam_params_path`.
   The board can have any size, but its markers must be from `DICT_6X6`. The numbers are explained in [`python_utils/README.md`](python_utils/README.md).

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
and where the images are (`images_path`) and where the results go (`save_path`).
A capture is the same as for the calibration: one folder per camera (`cam_0/00000.png`, ...), a few images of a still scene.
In the GT-LAB use the same [script](data_collection/gt_lab/README.md) for it, and [`show_on_tvs.py`](data_collection/gt_lab/README.md#show-the-patterns-on-the-tvs) to show the images on all TVs.

```bash
# 1. Images to show full screen on the TVs (ChArUco and checkerboard are the same as checker.py), one folder per pattern:
#    charuco/, checkerboard/, apriltag/. The names have the specs: squares, dictionary and board,
#    for example charuco/tv_1_charuco_16x9_5X5_1000_board3.png
python -m mc_calib.scene create-patterns configs/2026_12_01_lab_tvs_markers.yml -o tv_patterns

# 2. After the calibration: capture the TVs with their boards and the wall markers to images_path, find their poses
python -m mc_calib.scene map configs/2026_12_01_lab_tvs_markers.yml

# 3. Any time later: capture 1-3 images per camera, check that no camera moved
python -m mc_calib.scene check configs/2026_12_01_lab_tvs_markers.yml /path/to/new_capture
```

Images of `create-patterns`, each TV has its own board:

![Each TV has its own board](docs/images/tv_patterns.png)

| Pattern on the TVs (`tv_pattern`) | Which TV is it                                         | Partly visible board |
| --------------------------------- | ------------------------------------------------------ | -------------------- |
| `charuco`                         | Each TV shows its own board (`board` in the config)    | Yes                  |
| `apriltag`                        | Each TV shows its own tag ids                          | Yes                  |
| `checkerboard`                    | From the board size and the x of the TV (`tv_x_order`) | No, the whole board  |

`map` writes two files to `save_path` (or to `-o`). The cameras are copied unchanged:

| File                                           | What is inside                                                                                                                                                                                                   |
| ---------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `calibrated_cameras_data_with_TVs.yml`         | Cameras + `tv_N`: screen size in px and mm, `square_size_mm`, `num_square_width/height` and `camera_pose_matrix` (TV to first camera; origin: top-left corner of the screen, x right, y down, z into the screen) |
| `calibrated_cameras_data_with_TVs_markers.yml` | The same + `marker_<dictionary>_<id>`: dictionary, id, `size_mm` and `camera_pose_matrix` (origin: center of the marker, z into the wall)                                                                        |
| `Details/detected_TVs_markers_data.yml`        | Where each camera saw the points of the TVs and markers, `check` compares the new images with it                                                                                                                 |
| `TVs_markers/<camera>/`                        | Images of the capture: detected points (green), all points projected from the pose (red), outline (cyan: not detected here), axes, error                                                                         |
| `TVs_markers/z_debug/<camera>.jpg`             | The first of these images of every camera in one folder, to look through them fast                                                                                                                               |

A camera that disagrees with the others on a target (more than 5 px) is left out of its pose and reported.

Images of `map`, a part of one of them: the outlines are exactly on the wall markers and TVs.

![Wall markers and TVs with their outlines](docs/images/tvs_markers.jpg)

`check` compares each camera with the map: the shift is given in mm on a point at `at_distance_mm`, the worst
place (a TV, a sheet of markers) counts. A TV or marker that moved is reported and not held against the cameras.

| Column of `check`      | Compares the detected points with                                               | On the images of `map`                  |
| ---------------------- | ------------------------------------------------------------------------------- | --------------------------------------- |
| `shift mm`, `shift px` | the points detected in the images of `map` (`worst place`). Gives the status    | 0                                       |
| `error mm`, `error px` | the points projected with the calibration. Gives the status if the shift is `-` | a few mm: the errors of the calibration |

The images of the last check are in `TVs_markers_health_check/` of `save_path` (same folders as `TVs_markers/`): if a camera moved, all
its red points (where the map says) are shifted the same way from the green ones (detected). Each check replaces them.
The frame around an image is the status of its camera: green OK, orange WARN, red FAIL, gray not checked.

Here the camera on the right was turned by only 0.5°. A red point without a green one near it was just not found in this image:

![A camera that is OK and a camera that moved](docs/images/health_check.jpg)

Exit code: 0 all OK, 1 a warning or a camera that sees no target, 2 a camera failed, 3 could not run.

## Look at the Cameras in 3D

```bash
python python_utils/show_cameras.py -d data/my_dataset/results
```

The page opens in the browser. Check that the cameras are where they really are and look in the right direction.
Click a camera to see the distances to the others, and compare one or two of them with a tape measure. This is the only check that can find a wrong `square_size`.

![The cameras in 3D](docs/images/cameras_3d.png)

The TVs (blue) and wall markers (yellow) are drawn only if `mc_calib.scene map` found them.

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
