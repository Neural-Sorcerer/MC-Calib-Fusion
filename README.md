# 📚 About MC-Calib-Fusion

**MC-Calib-Fusion** finds the intrinsics and the relative poses of several cameras from images of ChArUco boards.
The cameras can be perspective or fisheye, and they don't have to see the same board at the same time.

It is a pure Python version of [MC-Calib](https://github.com/rameau-fr/MC-Calib) by Rameau et al. ([paper](docs/MC-Calib.pdf)), released under the [MIT License](LICENSE).
The C++ version is in the [`legacy`](https://github.com/Neural-Sorcerer/MC-Calib-Fusion/tree/legacy) branch.

![MC-Calib](docs/illustration.png)

## Quick Start

You need [conda](https://docs.conda.io/en/latest/miniconda.html). The only libraries are `numpy` and `opencv`.

```bash
# 1. Install
conda create -n mc-calib python=3.12
conda activate mc-calib
pip install -e .

# 2. Calibrate
mc-calib calibrate configs/calib_param_gaze_lab_main.yml
```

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
   dataset/
   ├── cam_0/              folder name = camera name
   │   ├── 00000.png       same name in all cameras = same time
   │   └── 00001.png
   └── DMS_sr00123/
       ├── 00000.png
       └── 00001.png
   ```

   - **Folders**: list them in `camera_names`. Use only latin letters, digits, `_` and `-`, and start with a letter or `_`. The first camera is the origin of all poses.
   - **Images**: `jpg`, `jpeg`, `png`, `bmp`, `jp2`, `tif`, `tiff`. Other files and subfolders are ignored. If a camera has no image for a frame, only this camera is skipped in this frame.

3. **Write a config**

   Copy a config from `configs/` and edit it, each parameter is explained there.
   Relative paths are relative to **the folder of the config**.

4. **Run the calibration**

   ```bash
   mc-calib calibrate configs/my_config.yml
   ```

5. **Check the results**

   Look at the mean reprojection error in the log and at the images in `Reprojection/`: red (projected) dots must be hidden under green (detected) dots.
   The scripts in `python_utils` draw the cameras and the errors:

   ```bash
   pip install -e ".[analysis]"
   python python_utils/post_calibration_analysis.py -d path/to/save_path
   ```

## Results

All files are saved to `save_path`:

| File | What is inside |
|------|----------------|
| `calibrated_cameras_data.yml` | **Main result.** For each camera: `camera_matrix`, `distortion_vector`, `distortion_type` (0: perspective, 1: fisheye), image size and `camera_pose_matrix` (4x4, moves a point from this camera to the first camera) |
| `calibrated_objects_data.yml` | 3D corners of each object. 5xN matrix, rows: x, y, z, board id, corner id |
| `calibrated_objects_pose_data.yml` | Pose of the object in each camera and frame. 6xN matrix, rows: rotation vector (3), translation (3) |
| `calibrated_boards_poses_data.yml` | Pose of each detected board in its camera. One line per board: camera, board, frame, 3x3 rotation, translation |
| `reprojection_error_data.yml` | Reprojection error of each corner, by frame and camera |
| `detected_keypoints_data.yml` | Detected corners. Write its path to `keypoints_path` to skip the detection next time |
| `Detection/`, `Reprojection/` | Images with the detected and projected corners |

The unit of all distances is the unit of `square_size` in the config.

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
