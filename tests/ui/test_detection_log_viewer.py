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


# ── post-processed view ──────────────────────────────────────────────────────


def _two_lamellae(shape=(40, 60)):
    """A mask with two lamella pieces: 100 px at the left, 20 px at the right."""
    mask = np.zeros(shape, dtype=np.uint8)
    mask[10:20, 5:15] = 1  # centre (9.5, 14.5) -> detected as (9, 14)
    mask[10:12, 40:50] = 1  # centre (44.5, 10.5) -> detected as (44, 10)
    return mask


def _detection(name="LamellaCentre", model_px=(9, 14), pix_threshold=None):
    from fibsem.ui.widgets.detection_log_viewer import LoggedDetection, LoggedFeature

    return LoggedDetection(
        fname="ml-1",
        beam_type="ION",
        pixelsize=1e-8,
        checkpoint="m.pt",
        features=[
            LoggedFeature(
                name=name,
                px=model_px,
                dpx=(0.0, 0.0),
                dm=(0.0, 0.0),
                is_correct=True,
                pix_threshold=pix_threshold,
            )
        ],
    )


def test_the_kept_piece_is_the_one_matching_the_logged_point():
    from fibsem.ui.widgets.detection_log_viewer import (
        discarded_index,
        postprocess_detection,
    )

    mask = _two_lamellae()
    labels, (result,) = postprocess_detection(
        _detection(model_px=(9, 14), pix_threshold=10), mask
    )

    assert result.supported and result.n_pieces == 2
    assert result.kept_pixels == 100 and result.threshold == 10
    assert result.threshold_logged
    assert result.redetected_px == (9.0, 14.0) and result.distance_px == 0.0
    assert np.all(labels[10:20, 5:15] == 1)  # kept, in the lamella class
    assert np.all(labels[10:12, 40:50] == discarded_index())


def test_a_logged_threshold_replaces_the_default():
    from fibsem.ui.widgets.detection_log_viewer import postprocess_detection

    # the gate the run used is above the small piece: it detects (0, 0), as it did
    _, (result,) = postprocess_detection(
        _detection(model_px=(0, 0), pix_threshold=50), _two_lamellae()
    )
    assert result.redetected_px == (0.0, 0.0)
    assert result.kept_pixels == 20  # the small piece, which failed the gate

    _, (default,) = postprocess_detection(_detection(model_px=(9, 14)), _two_lamellae())
    assert not default.threshold_logged and default.threshold == 500


def test_volume_block_pieces_are_filled_to_their_hull():
    from fibsem.ui.widgets.detection_log_viewer import postprocess_detection

    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[5:25, 5:25] = 6
    mask[10:20, 10:25] = 0  # a notch the hull fills back in
    labels, (result,) = postprocess_detection(
        _detection(name="VolumeBlockCentre", model_px=(14, 14)), mask
    )
    assert result.hulled and result.n_pieces == 1
    assert np.all(labels[10:20, 10:24] == 6)


def test_features_without_post_processing_are_marked_unsupported():
    from fibsem.ui.widgets.detection_log_viewer import postprocess_detection

    labels, (result,) = postprocess_detection(
        _detection(name="NeedleTip"), _two_lamellae()
    )
    assert not result.supported
    assert not labels.any()


def test_the_viewer_toggles_to_the_post_processed_mask(qapp, tmp_path):
    from fibsem.ui.widgets.detection_log_viewer import discarded_index

    with open(os.path.join(tmp_path, "data.csv"), "w", newline="") as f:
        f.write(HEADER.strip() + ",pix_threshold\n")
        f.write(
            "feature_detection,ml-1,LamellaCentre,True,ION,1e-08,m.pt,9,14,0,0,0,0,10\n"
        )
    FibsemImage(data=np.zeros((40, 60), dtype=np.uint8)).save(
        os.path.join(tmp_path, "ml-1")
    )
    os.makedirs(os.path.join(tmp_path, "mask"))
    Image.fromarray(_two_lamellae()).save(os.path.join(tmp_path, "mask", "ml-1.tif"))

    viewer = DetectionLogViewer(root=str(tmp_path))
    try:
        assert viewer.detections[0].features[0].pix_threshold == 10
        assert not np.any(viewer.mask_overlay._mask == discarded_index())

        viewer.radio_postprocessed.setChecked(True)
        assert np.any(viewer.mask_overlay._mask == discarded_index())
        text = viewer.info.toPlainText()
        assert "Pieces of" in text and "Matches the logged model point" in text

        viewer.radio_model.setChecked(True)
        assert np.array_equal(viewer.mask_overlay._mask, _two_lamellae())
    finally:
        viewer.close()
