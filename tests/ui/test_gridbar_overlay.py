"""Grid bars: rotation, and dragging only while the bars own the canvas."""

import math
import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PyQt5")

from fibsem.ui.widgets.canvas.image_canvas import FibsemImageCanvas  # noqa: E402
from fibsem.ui.widgets.canvas.overlays.gridbar_overlay import (  # noqa: E402
    GridBarOverlay,
)


@pytest.fixture
def canvas(qapp):
    canvas = FibsemImageCanvas()
    canvas.resize(400, 300)
    canvas.set_array(np.zeros((300, 400), dtype=np.uint8))
    yield canvas
    canvas.close()


@pytest.fixture
def overlay(canvas):
    overlay = GridBarOverlay()
    canvas.add_overlay(overlay)
    overlay.set_visible(True)
    overlay.set_lattice((200.0, 150.0), pitch=50.0, bar_width=5.0)
    return overlay


def _slopes(overlay):
    """Each drawn bar's direction, as an angle in degrees in [0, 180)."""
    angles = set()
    for line in overlay._artists:
        (x0, x1), (y0, y1) = line.get_xdata(), line.get_ydata()
        angles.add(round(math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180.0, 6))
    return angles


def _event(canvas, x, y, button=1):
    return SimpleNamespace(inaxes=canvas._ax, button=button, xdata=x, ydata=y)


def test_unrotated_bars_are_horizontal_and_vertical(overlay):
    assert _slopes(overlay) == {0.0, 90.0}


def test_rotated_bars_turn_anticlockwise_on_screen(overlay):
    overlay.set_lattice((200.0, 150.0), pitch=50.0, bar_width=5.0, angle=30.0)

    # The image axis points down, so anticlockwise on screen is -30 in data.
    assert _slopes(overlay) == {150.0, 60.0}


def test_a_drag_moves_the_lattice_while_it_owns_the_canvas(canvas, overlay):
    moved = []
    overlay.on_moved = moved.append
    canvas.enter_overlay_mode(overlay, "Grid bar drag")

    overlay._on_press(_event(canvas, 100.0, 100.0))
    assert canvas._overlay_consuming_event  # the canvas does not pan as well
    overlay._on_motion(_event(canvas, 130.0, 90.0))
    overlay._on_release(_event(canvas, 130.0, 90.0))

    assert overlay.centre == pytest.approx((230.0, 140.0))
    assert moved == [pytest.approx((230.0, 140.0))]
    assert not canvas._overlay_consuming_event


def test_outside_edit_mode_a_drag_is_the_canvas_pan(canvas, overlay):
    moved = []
    overlay.on_moved = moved.append

    overlay._on_press(_event(canvas, 100.0, 100.0))
    overlay._on_motion(_event(canvas, 130.0, 90.0))
    overlay._on_release(_event(canvas, 130.0, 90.0))

    assert overlay.centre == (200.0, 150.0)
    assert moved == []
    assert not canvas._overlay_consuming_event
