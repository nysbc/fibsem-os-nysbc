"""Beam overlap on rectangle patterns: settable per pattern, 0 keeps the app file's."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from fibsem.milling.patterning.patterns2 import (
    FibsemRectangleSettings,
    RectanglePattern,
    TrenchPattern,
    UndercutPattern,
)


@pytest.mark.parametrize(
    "pattern",
    [RectanglePattern(), TrenchPattern(fillet=1e-6), UndercutPattern()],
    ids=lambda p: p.name,
)
def test_overlap_reaches_every_rectangle(pattern):
    pattern.overlap_x, pattern.overlap_y = 90.0, 50.0  # percent, as typed
    rectangles = [s for s in pattern.define() if isinstance(s, FibsemRectangleSettings)]
    assert rectangles
    # the shapes carry the fraction AutoScript takes
    assert all((r.overlap_x, r.overlap_y) == (0.9, 0.5) for r in rectangles)


@pytest.mark.parametrize("cls", [RectanglePattern, TrenchPattern, UndercutPattern])
def test_overlap_is_advanced_saved_and_defaults_to_off(cls):
    pattern = cls(overlap_x=80.0, overlap_y=70.0)
    assert {"overlap_x", "overlap_y"} <= set(pattern.advanced_attributes)

    restored = cls.from_dict(pattern.to_dict())
    assert (restored.overlap_x, restored.overlap_y) == (80.0, 70.0)

    # a protocol saved before overlap existed: 0, the application file's overlap
    ddict = pattern.to_dict()
    del ddict["overlap_x"], ddict["overlap_y"]
    old = cls.from_dict(ddict)
    assert (old.overlap_x, old.overlap_y) == (0.0, 0.0)


def _draw(settings: FibsemRectangleSettings) -> SimpleNamespace:
    """Run ThermoMicroscope.draw_rectangle against a fake AutoScript pattern."""
    autoscript = pytest.importorskip("fibsem.microscopes.autoscript")
    pattern = SimpleNamespace()
    microscope = MagicMock()
    microscope.connection.patterning.create_rectangle.return_value = pattern
    microscope.get_available_values.return_value = ["TopToBottom"]
    microscope._patterns = []
    autoscript.ThermoMicroscope.draw_rectangle.__wrapped__(microscope, settings)
    return pattern


def _rectangle(**kwargs) -> FibsemRectangleSettings:
    return FibsemRectangleSettings(
        width=1e-6, height=1e-6, depth=1e-6, centre_x=0, centre_y=0, **kwargs
    )


def test_a_set_overlap_is_sent_to_the_microscope():
    pattern = _draw(_rectangle(overlap_x=0.9, overlap_y=0.5))
    assert (pattern.overlap_x, pattern.overlap_y) == (0.9, 0.5)


def test_zero_overlap_leaves_the_application_files():
    pattern = _draw(_rectangle(overlap_x=0.0, overlap_y=0.6))
    assert not hasattr(pattern, "overlap_x")
    assert pattern.overlap_y == 0.6
