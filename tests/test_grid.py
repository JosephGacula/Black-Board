"""Tests for the grid that can be shown over the frame preview."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import QApplication

from blackboard.ui.main_window import MainWindow
from blackboard.ui.widgets import PreviewLabel


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def gray_preview(app, width=400, height=300):
    """A preview showing a plain mid-gray picture, sized to fit the label."""
    preview = PreviewLabel()
    preview.resize(width, height)
    pixmap = QPixmap(width, height)
    pixmap.fill(QColor(120, 120, 120))
    preview.setPixmap(pixmap)
    return preview


def pixel(preview, x, y):
    return preview.grab().toImage().pixelColor(x, y).getRgb()[:3]


def test_grid_is_off_by_default(app):
    preview = gray_preview(app)
    assert preview.grid_on is False
    assert pixel(preview, 133, 100) == (120, 120, 120)


def test_grid_draws_lines_at_thirds(app):
    preview = gray_preview(app)
    preview.set_grid(True)
    assert pixel(preview, 133, 50) != (120, 120, 120)     # on the first vertical line
    assert pixel(preview, 267, 50) != (120, 120, 120)     # on the second
    assert pixel(preview, 50, 100) != (120, 120, 120)     # on the first horizontal line
    assert pixel(preview, 50, 200) != (120, 120, 120)     # on the second
    assert pixel(preview, 60, 50) == (120, 120, 120)      # between the lines, untouched


def test_grid_goes_away_again(app):
    preview = gray_preview(app)
    preview.set_grid(True)
    preview.set_grid(False)
    assert pixel(preview, 133, 50) == (120, 120, 120)


def test_grid_follows_the_picture_not_the_label(app):
    # A wide picture in a tall label has empty bands above and below it
    preview = PreviewLabel()
    preview.resize(400, 400)
    pixmap = QPixmap(400, 200)
    pixmap.fill(QColor(120, 120, 120))
    preview.setPixmap(pixmap)
    preview.set_grid(True)
    # the picture covers y = 100..300, so its first horizontal line is at about y = 167
    assert pixel(preview, 50, 167) != (120, 120, 120)
    assert pixel(preview, 50, 133) == (120, 120, 120)     # a label third, not a picture third


def test_no_grid_is_drawn_without_a_picture(app):
    preview = PreviewLabel()
    preview.resize(400, 300)
    preview.setText("No video")
    preview.set_grid(True)
    preview.grab()           # must not crash with nothing to draw on


def test_window_grid_checkbox_toggles_the_preview(app):
    window = MainWindow()
    assert not window.grid_check.isEnabled()              # nothing to draw on yet
    window.grid_check.setEnabled(True)
    window.grid_check.setChecked(True)
    assert window.preview.grid_on is True
    window.grid_check.setChecked(False)
    assert window.preview.grid_on is False