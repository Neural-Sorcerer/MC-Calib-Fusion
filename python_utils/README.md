# Scripts to check the calibration results

The order of all steps is in the [main README](../README.md#calibration-steps).
Install their libraries and run them from the root of the repository: `pip install -e ".[analysis]"`

- **`calibration_metrics.py`: how good is a calibration, and which one is better**

    ```bash
    # One calibration
    python python_utils/calibration_metrics.py -d data/my_dataset/results

    # Compare several ones. Use the same corners for all, otherwise the comparison is not fair
    python python_utils/calibration_metrics.py -d results_1 results_2 --keypoints path/to/detected_keypoints_data.yml
    ```

    It prints the tables and saves them to `Details/metrics.json` in each folder. Distances have the unit of `square_size`.

    | Number              | What it means                                                                                                                                                                                                      |
    | ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
    | Reprojection error  | The error of the calibration on its own corners, the same as in the log                                                                                                                                            |
    | Square side error   | Each corner is triangulated to 3D. How wrong is the length of a square side                                                                                                                                        |
    | Board corner error  | How far the 3D corners are from the real flat board                                                                                                                                                                |
    | Scale error         | All distances are too long (+) or too short (-)                                                                                                                                                                    |
    | Other cameras check | The corner is found in 3D without this camera, then compared with what this camera sees. A big value: this camera **or** its neighbors have a wrong pose or intrinsics. It needs corners seen by 3 or more cameras |
    | Coverage            | Part of the image that has corners. A small value: the distortion is not reliable at the empty places                                                                                                              |

    A calibration looks better on its own corners. So the best check is a new recording that was not used for any of the
    compared calibrations: give its `detected_keypoints_data.yml` to `--keypoints`.

    If matplotlib is installed (`pip install matplotlib`), it also draws charts to `Charts/` in each folder:

    | Chart                  | What to look for                                                                            |
    | ---------------------- | ------------------------------------------------------------------------------------------- |
    | `01_reprojection.png`  | A camera with a much bigger error than the others                                           |
    | `02_accuracy_3d.png`   | The error in 3D, how it grows with the distance, which camera doesn't agree with the others |
    | `03_coverage.png`      | Empty places in the images: move the board there next time                                  |
    | `04_common_boards.png` | Pairs of cameras with few common boards: their relative position is weak                    |
    | `05_frames.png`        | Bad frames. The number is the frame in the log and in `Reprojection/`                       |
    | `06_distortion.png`    | Each camera alone. The error grows to the image border: the distortion can be wrong         |

    What it can't see: a wrong `square_size` in the config, and the position of cameras that never see the same corners.

- **`show_cameras.py`: the cameras in 3D in the browser**

    ```bash
    python python_utils/show_cameras.py -d data/my_dataset/results
    ```

    Drag to rotate, scroll to zoom, right button to move. Click a camera to see its position and the distances to the
    others: they are easy to compare with a tape measure. The page is saved to `Charts/cameras_3d.html`. It is one file
    and works without internet.

    The TVs and wall markers are drawn too if `mc_calib.scene map` found them. The first of these files is shown:
    `calibrated_cameras_data_with_TVs_markers.yml`, `calibrated_cameras_data_with_TVs.yml`, `calibrated_cameras_data.yml`.
    A file with TVs is skipped if the rig was calibrated again after `map`.

    TVs and markers have their real size and the scene is levelled by the TVs, without them by the first camera.
    `Camera size` changes only how big the cameras are drawn. The height of the floor grid is a guess, it can be hidden.

- convert the results to JSON `convert_calibration_to_json.py`

    ```bash
    python python_utils/convert_calibration_to_json.py path/to/calibrated_cameras_data.yml
    ```
