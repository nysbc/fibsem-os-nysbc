"""Read-only viewer for the ML detection log.

``save_ml_feature_data`` (fibsem/detection/utils.py) logs every confirmed detection to
``cfg.DATA_ML_PATH``: one ``data.csv`` row per feature, the image as ``<fname>.tif`` and
its class mask as ``mask/<fname>.tif``. This window shows one logged detection at a
time, newest first: the image with the mask overlaid in the segmentation-config colours
and each feature at its logged pixel. It only reads, and only loads the images it shows.
"""

from __future__ import annotations

import csv
import logging
import os
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QKeySequence, QTextOption
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QShortcut,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from fibsem import config as cfg
from fibsem.structures import FibsemImage
from fibsem.ui.stylesheets import SECONDARY_BUTTON_STYLESHEET
from fibsem.ui.tokens import (
    BORDER_COLOR,
    PANEL_COLOR,
    SURFACE_COLOR,
    TEXT_COLOR,
    TEXT_MUTED_COLOR,
    WARN_COLOR,
)
from fibsem.ui.widgets.canvas.image_canvas import FibsemImageCanvas
from fibsem.ui.widgets.canvas.overlays.mask_overlay import MaskOverlay
from fibsem.ui.widgets.canvas.overlays.point_overlay import PointsOverlay

_logger = logging.getLogger(__name__)

# Detections kept in memory. The log can hold thousands, so the rest load when shown.
_CACHE_SIZE = 5
# Where the model put a point the user then moved: amber, so it reads as a warning.
_MODEL_POINT_COLOUR = WARN_COLOR


# ── the log ──────────────────────────────────────────────────────────────────


@dataclass
class LoggedFeature:
    """One data.csv row: a feature as the user confirmed it."""

    name: str
    px: Tuple[float, float]  # the confirmed point, in image pixels
    dpx: Tuple[float, float]  # the model's point minus the confirmed point
    dm: Tuple[float, float]  # dpx in metres
    is_correct: bool  # the user left the model's point where it was

    @property
    def model_px(self) -> Tuple[float, float]:
        """Where the model put the point, before any correction."""
        return (self.px[0] + self.dpx[0], self.px[1] + self.dpx[1])


@dataclass
class LoggedDetection:
    """Every data.csv row sharing one fname: one image, one mask, its features."""

    fname: str
    beam_type: str
    pixelsize: float
    checkpoint: str
    features: List[LoggedFeature] = field(default_factory=list)

    # the same suffix rule the writer uses (FibsemImage.save and the mask save)
    def image_path(self, root: str) -> Path:
        return Path(root, self.fname).with_suffix(".tif")

    def mask_path(self, root: str) -> Path:
        return Path(root, "mask", self.fname).with_suffix(".tif")


def _float(value, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return default if np.isnan(result) else result


def read_detection_log(root: str) -> List[LoggedDetection]:
    """Every detection in ``root/data.csv``, newest first. Reads the csv only."""
    path = os.path.join(root, "data.csv")
    if not os.path.exists(path):
        return []
    detections: "OrderedDict[str, LoggedDetection]" = OrderedDict()
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            fname = row.get("fname")
            if not fname:
                continue
            detection = detections.get(fname)
            if detection is None:
                detection = detections[fname] = LoggedDetection(
                    fname=fname,
                    beam_type=row.get("beam_type") or "",
                    pixelsize=_float(row.get("pixelsize")),
                    checkpoint=row.get("checkpoint") or "",
                )
            detection.features.append(
                LoggedFeature(
                    name=row.get("feature") or "",
                    px=(_float(row.get("px.x")), _float(row.get("px.y"))),
                    dpx=(_float(row.get("dpx.x")), _float(row.get("dpx.y"))),
                    dm=(_float(row.get("dm.x")), _float(row.get("dm.y"))),
                    is_correct=str(row.get("is_correct")).strip().lower() == "true",
                )
            )
    # the writer appends, so the file is oldest first
    return list(reversed(detections.values()))


def _feature_colour(name: str) -> str:
    """The colour the detection widget draws this feature in; white if unknown."""
    try:
        from fibsem.detection.detection import get_feature

        return get_feature(name).color
    except Exception:
        return "white"


# ── the window ───────────────────────────────────────────────────────────────


class DetectionLogViewer(QWidget):
    """Browse the detection log one image at a time; Left/Right step through it."""

    def __init__(self, root: Optional[str] = None, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.root = root or cfg.DATA_ML_PATH
        self.detections: List[LoggedDetection] = []
        self.index = 0
        self._cache: "OrderedDict[str, Tuple[Optional[FibsemImage], Optional[np.ndarray]]]" = OrderedDict()
        self._point_overlays: List[PointsOverlay] = []

        self.setWindowTitle("Detections")
        self.setStyleSheet(f"background-color: {SURFACE_COLOR}; color: {TEXT_COLOR};")
        self._setup_ui()

        # on the window, so they work whichever child has focus
        for key, slot in (
            (Qt.Key_Left, self.show_previous),
            (Qt.Key_Right, self.show_next),
        ):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(slot)

        self.reload()

    def _setup_ui(self) -> None:
        self.canvas = FibsemImageCanvas()
        self.mask_overlay = MaskOverlay()
        self.canvas.add_overlay(self.mask_overlay)

        panel = QWidget()
        panel.setFixedWidth(320)
        panel.setStyleSheet(
            f"background-color: {PANEL_COLOR}; border: 1px solid {BORDER_COLOR};"
        )
        side = QVBoxLayout(panel)

        self.label_title = QLabel("Feature Detection")
        font = QFont()
        font.setPointSize(9)
        font.setBold(True)
        self.label_title.setFont(font)
        self.label_title.setStyleSheet("border: none;")

        self.label_position = QLabel("")
        self.label_position.setWordWrap(True)
        self.label_position.setStyleSheet(f"border: none; color: {TEXT_MUTED_COLOR};")

        # A text box rather than a label so long file and checkpoint names wrap
        # mid-word. (Zero-width spaces in a label did the same, but crashed Qt's
        # text layout once the main window's fonts were loaded.)
        self.info = QTextEdit()
        self.info.setReadOnly(True)
        self.info.setWordWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        self.info.setStyleSheet("border: none;")

        self.button_previous = QPushButton("◀ Previous")
        self.button_next = QPushButton("Next ▶")
        self.button_reload = QPushButton("Reload")
        self.button_reload.setToolTip("Read the log again, to pick up new detections")
        for button in (self.button_previous, self.button_next, self.button_reload):
            button.setStyleSheet(SECONDARY_BUTTON_STYLESHEET)
            button.setFocusPolicy(Qt.NoFocus)  # keep the arrow keys for browsing
        self.button_previous.clicked.connect(self.show_previous)
        self.button_next.clicked.connect(self.show_next)
        self.button_reload.clicked.connect(self.reload)

        nav = QHBoxLayout()
        nav.addWidget(self.button_previous)
        nav.addWidget(self.button_next)

        side.addWidget(self.label_title)
        side.addWidget(self.label_position)
        side.addWidget(self.info, stretch=1)
        side.addLayout(nav)
        side.addWidget(self.button_reload)

        layout = QHBoxLayout(self)
        layout.addWidget(self.canvas, stretch=1)
        layout.addWidget(panel)

    # ── navigation ──

    def reload(self) -> None:
        """Re-read data.csv and show the newest detection."""
        try:
            self.detections = read_detection_log(self.root)
        except Exception:
            _logger.exception("Could not read the detection log in %s", self.root)
            self.detections = []
        self._cache.clear()
        self.show_index(0)

    def show_next(self) -> None:
        self.show_index(self.index + 1)

    def show_previous(self) -> None:
        self.show_index(self.index - 1)

    def show_index(self, index: int) -> None:
        if not self.detections:
            self.index = 0
            self._clear_points()
            self.mask_overlay.clear()
            self.canvas.clear()
            self.canvas.set_hint(None)
            self.canvas.set_legend(None)
            self.label_position.setText("")
            self.info.setHtml(f"No detections logged.{self._folder_html()}")
            self._update_buttons()
            return
        self.index = max(0, min(index, len(self.detections) - 1))
        detection = self.detections[self.index]
        image, mask = self._load(detection)

        self._clear_points()
        if image is None:
            self.mask_overlay.clear()
            self.canvas.clear()
            self.canvas.set_hint("Image file is missing")
        else:
            self.canvas.set_image(image)
            self.canvas.set_hint(None)
            if mask is not None and mask.shape[:2] == image.data.shape[:2]:
                self.mask_overlay.set_mask(mask)
            else:
                self.mask_overlay.clear()
            self._draw_points(detection)
        self.canvas.set_legend(self._legend(mask))
        self.canvas.set_title(detection.fname)

        self.label_position.setText(
            f"{self.index + 1} / {len(self.detections)}, newest first\n"
            "Left / Right arrow keys to browse"
        )
        self.info.setHtml(self._info_html(detection, image, mask) + self._folder_html())
        self._update_buttons()

    def _update_buttons(self) -> None:
        self.button_previous.setEnabled(self.index > 0)
        self.button_next.setEnabled(self.index < len(self.detections) - 1)

    # ── loading ──

    def _load(
        self, detection: LoggedDetection
    ) -> Tuple[Optional[FibsemImage], Optional[np.ndarray]]:
        """The image and mask for one detection, through a small cache."""
        if detection.fname in self._cache:
            self._cache.move_to_end(detection.fname)
            return self._cache[detection.fname]

        image = None
        image_path = detection.image_path(self.root)
        if image_path.exists():
            try:
                image = FibsemImage.load(str(image_path))
            except Exception:
                _logger.exception("Could not load detection image %s", image_path)

        mask = None
        mask_path = detection.mask_path(self.root)
        if mask_path.exists():
            try:
                from PIL import Image

                with Image.open(mask_path) as im:
                    mask = np.array(im)
            except Exception:
                _logger.exception("Could not load detection mask %s", mask_path)

        self._cache[detection.fname] = (image, mask)
        while len(self._cache) > _CACHE_SIZE:
            self._cache.popitem(last=False)
        return image, mask

    # ── drawing ──

    def _clear_points(self) -> None:
        for overlay in self._point_overlays:
            self.canvas.remove_overlay(overlay)
        self._point_overlays = []

    def _add_points(self, points, colour: str, marker: str, labels: List[str]) -> None:
        overlay = PointsOverlay(color=colour, marker=marker, size=16)
        self.canvas.add_overlay(overlay)
        overlay.set_points(points, labels=labels)
        self._point_overlays.append(overlay)

    def _draw_points(self, detection: LoggedDetection) -> None:
        for feature in detection.features:
            if not feature.is_correct:
                # where the model put it, under the point the user moved it to
                self._add_points(
                    [feature.model_px], _MODEL_POINT_COLOUR, "x", ["model"]
                )
            self._add_points(
                [feature.px], _feature_colour(feature.name), "+", [feature.name]
            )

    def _legend(self, mask: Optional[np.ndarray]):
        """A swatch for each mask class present, in the segmentation-config colours."""
        if mask is None:
            return None
        try:
            from fibsem.segmentation.config import CLASS_COLORS, CLASS_LABELS
        except Exception:
            return None
        entries = []
        for class_id in np.unique(mask):
            class_id = int(class_id)
            if class_id == 0 or class_id not in CLASS_COLORS:
                continue  # background is drawn transparent
            entries.append(
                (CLASS_COLORS[class_id], CLASS_LABELS.get(class_id, str(class_id)))
            )
        return entries or None

    def _info_html(
        self,
        detection: LoggedDetection,
        image: Optional[FibsemImage],
        mask: Optional[np.ndarray],
    ) -> str:
        muted = f"color: {TEXT_MUTED_COLOR};"
        rows = [
            ("File", detection.fname),
            ("Beam", detection.beam_type or "-"),
            ("Pixel size", f"{detection.pixelsize * 1e9:.1f} nm"),
            ("Checkpoint", detection.checkpoint or "-"),
        ]
        if image is not None:
            h, w = image.data.shape[:2]
            rows.append(("Image", f"{w} x {h}"))
        if mask is None:
            rows.append(("Mask", "missing"))
        html = "".join(f"<span style='{muted}'>{k}:</span> {v}<br>" for k, v in rows)

        for feature in detection.features:
            x, y = feature.px
            html += f"<br><b>{feature.name}</b><br>"
            html += f"<span style='{muted}'>Point:</span> ({x:.1f}, {y:.1f}) px<br>"
            if feature.is_correct:
                html += f"<span style='{muted}'>User corrected:</span> No<br>"
                continue
            mx, my = feature.model_px
            dx, dy = feature.dm
            html += (
                f"<span style='color: {WARN_COLOR};'>User corrected:</span> Yes<br>"
                f"<span style='{muted}'>Model point:</span> ({mx:.1f}, {my:.1f}) px<br>"
                f"<span style='{muted}'>Moved by:</span> "
                f"{-dx * 1e6:.2f}, {-dy * 1e6:.2f} µm<br>"
            )
        return html

    def _folder_html(self) -> str:
        return (
            f"<br><br><span style='color: {TEXT_MUTED_COLOR}; font-size: 10px;'>"
            f"Read only: {self.root}</span>"
        )


def main() -> None:
    from PyQt5.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    viewer = DetectionLogViewer()
    viewer.resize(1280, 760)
    viewer.show()
    app.exec_()


if __name__ == "__main__":
    main()
