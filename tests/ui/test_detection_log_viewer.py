"""The detection log viewer: reading data.csv, and browsing one detection at a time."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PyQt5")

from PIL import Image

from fibsem.structures import FibsemImage
from fibsem.ui.widgets.detection_log_viewer import (
    DetectionLogViewer,
    read_detection_log,
)

HEADER = "msg,fname,feature,is_correct,beam_type,pixelsize,checkpoint,px.x,px.y,dpx.x,dpx.y,dm.x,dm.y\n"


def _write_log(root, rows):
    with open(os.path.join(root, "data.csv"), "w", newline="") as f:
        f.write(HEADER)
        for row in rows:
            f.write(row + "\n")


def _write_images(root, fname, shape=(8, 12)):
    FibsemImage(data=np.zeros(shape, dtype=np.uint8)).save(os.path.join(root, fname))
    os.makedirs(os.path.join(root, "mask"), exist_ok=True)
    mask = np.zeros(shape, dtype=np.uint8)
    mask[2:4, 3:6] = 1
    Image.fromarray(mask).save(os.path.join(root, "mask", f"{fname}.tif"))


def test_rows_group_by_file_newest_first(tmp_path):
    _write_log(
        tmp_path,
        [
            "feature_detection,ml-1,LamellaCentre,True,ION,1e-08,m.pt,5,6,0,0,0,0",
            "feature_detection,ml-2,NeedleTip,True,ION,1e-08,m.pt,1,2,0,0,0,0",
            "feature_detection,ml-2,LamellaCentre,False,ION,1e-08,m.pt,7,4,-7,-4,-7e-08,-4e-08",
        ],
    )

    log = read_detection_log(str(tmp_path))

    assert [d.fname for d in log] == ["ml-2", "ml-1"]  # the file is appended to
    corrected = log[0].features[1]
    assert corrected.is_correct is False
    # dpx is the model's point minus the confirmed one
    assert corrected.model_px == (0.0, 0.0)


def test_no_log_is_no_detections(tmp_path):
    assert read_detection_log(str(tmp_path)) == []


def test_the_viewer_browses_one_detection_at_a_time(qapp, tmp_path):
    _write_log(
        tmp_path,
        [
            "feature_detection,ml-1,LamellaCentre,True,ION,1e-08,m.pt,5,6,0,0,0,0",
            "feature_detection,ml-2,LamellaCentre,False,ION,1e-08,m.pt,7,4,-7,-4,-7e-08,-4e-08",
        ],
    )
    _write_images(tmp_path, "ml-1")
    _write_images(tmp_path, "ml-2")

    viewer = DetectionLogViewer(root=str(tmp_path))
    try:
        assert viewer.index == 0
        assert viewer.detections[0].fname == "ml-2"
        # the corrected point and the model's point
        assert len(viewer._point_overlays) == 2
        assert len(viewer._cache) == 1  # only what has been shown is loaded

        viewer.show_next()
        assert viewer.index == 1
        assert len(viewer._point_overlays) == 1

        viewer.show_next()  # already at the oldest
        assert viewer.index == 1
        assert not viewer.button_next.isEnabled()
    finally:
        viewer.close()


def test_a_missing_image_still_shows_its_details(qapp, tmp_path):
    _write_log(
        tmp_path,
        ["feature_detection,ml-1,LamellaCentre,True,ION,1e-08,m.pt,5,6,0,0,0,0"],
    )

    viewer = DetectionLogViewer(root=str(tmp_path))
    try:
        assert "LamellaCentre" in viewer.info.toPlainText()
        assert "missing" in viewer.info.toPlainText()
    finally:
        viewer.close()
