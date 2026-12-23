"""
Scene
=====

Optional tool, independent of the calibration pipeline: after the calibration, find where the TVs and the wall markers
are, and later check that the cameras did not move.

    python -m mc_calib.scene create-patterns configs/scene_gtlab.yml
    python -m mc_calib.scene map configs/scene_gtlab.yml <capture folder>
    python -m mc_calib.scene check configs/scene_gtlab.yml <capture folder>
"""
