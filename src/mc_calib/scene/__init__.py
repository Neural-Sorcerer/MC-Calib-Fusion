"""
Scene
=====

Optional tool, independent of the calibration pipeline: after the calibration, find where the TVs and the wall markers
are, and later check that the cameras did not move.

    python -m mc_calib.scene create-patterns configs/2026_12_01_lab_tvs_markers.yml
    python -m mc_calib.scene map configs/2026_12_01_lab_tvs_markers.yml
    python -m mc_calib.scene check configs/2026_12_01_lab_tvs_markers.yml <new capture folder>
"""
